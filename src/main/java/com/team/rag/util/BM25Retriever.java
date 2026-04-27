package com.team.rag.util;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.huaban.analysis.jieba.JiebaSegmenter;
import com.huaban.analysis.jieba.SegToken;
import com.team.rag.bean.KnowledgeSegment;
import com.team.rag.mapper.KnowledgeSegmentMapper;
import dev.langchain4j.data.segment.TextSegment;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.util.*;
import java.util.stream.Collectors;

/**
 * BM25 关键词检索（真实实现，非 Jaccard 近似）。
 *
 * 标准公式（Okapi BM25）：
 *   score(D, Q) = Σ_{q in Q}  IDF(q) * ( f(q,D) * (k1 + 1) ) / ( f(q,D) + k1 * (1 - b + b * |D|/avgdl) )
 *   IDF(q) = ln( (N - df(q) + 0.5) / (df(q) + 0.5) + 1 )   // +1 让 IDF 恒为正
 *
 * 中文分词使用 jieba（SEARCH 模式，搜索引擎细粒度切分），并做了基本停用词过滤。
 *
 * 索引构建策略：懒加载 + 版本号失效。
 *   - 首次 retrieve() 时扫全表建索引。
 *   - DocumentService 上传新文档后调用 invalidateIndex()，下次 retrieve 会重建。
 *   - 小到中等规模知识库（< 10 万片段）完全够用；更大规模建议换 Lucene/Elasticsearch。
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class BM25Retriever {

    private final KnowledgeSegmentMapper knowledgeSegmentMapper;
    private final JiebaSegmenter segmenter = new JiebaSegmenter();

    @Value("${rag.hybrid-retrieval.bm25-top-k}")
    private Integer bm25TopK;

    @Value("${rag.bm25.k1:1.5}")
    private Double k1;

    @Value("${rag.bm25.b:0.75}")
    private Double b;

    // 简单的中英文通用停用词；面试被问可补充完整词表
    private static final Set<String> STOP_WORDS = Set.of(
            "的", "了", "是", "在", "和", "与", "或", "及", "也", "都", "就", "而", "但", "吗", "呢", "啊", "吧",
            "一", "一个", "这", "那", "这个", "那个", "什么", "怎么", "如何",
            "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "and", "or"
    );

    private volatile BM25Index index;
    private final Object indexLock = new Object();

    /** 由 DocumentService 在写入新分块后调用，触发下次 retrieve 重建索引 */
    public void invalidateIndex() {
        synchronized (indexLock) {
            index = null;
        }
        log.info("BM25 索引已标记失效，下次检索将重建");
    }

    public List<TextSegment> retrieve(String query) {
        log.info("开始 BM25 关键词检索，查询词：{}，返回前 {} 条，k1={}, b={}", query, bm25TopK, k1, b);
        BM25Index idx = ensureIndex();
        if (idx.size() == 0) {
            log.warn("BM25 检索：知识库为空");
            return Collections.emptyList();
        }

        List<String> qTokens = tokenize(query);
        if (qTokens.isEmpty()) {
            log.warn("BM25 检索：查询词分词为空");
            return Collections.emptyList();
        }

        double[] scores = idx.scoreAll(qTokens, k1, b);

        int topK = Math.min(bm25TopK == null ? 10 : bm25TopK, scores.length);
        List<Integer> topIdx = topKIndices(scores, topK);

        List<TextSegment> result = topIdx.stream()
                .filter(i -> scores[i] > 0)
                .map(i -> TextSegment.from(idx.originalTexts.get(i)))
                .collect(Collectors.toList());

        log.info("BM25 检索完成，命中 {} 条", result.size());
        return result;
    }

    /* ----------------------- 内部实现 ----------------------- */

    private BM25Index ensureIndex() {
        BM25Index local = index;
        if (local != null) return local;
        synchronized (indexLock) {
            if (index != null) return index;
            index = buildIndex();
            return index;
        }
    }

    private BM25Index buildIndex() {
        log.info("开始构建 BM25 索引...");
        long t0 = System.currentTimeMillis();
        List<KnowledgeSegment> records = knowledgeSegmentMapper.selectList(new LambdaQueryWrapper<>());
        if (records == null || records.isEmpty()) {
            return BM25Index.empty();
        }
        List<String> originals = new ArrayList<>(records.size());
        List<List<String>> tokenized = new ArrayList<>(records.size());
        for (KnowledgeSegment r : records) {
            originals.add(r.getContent());
            tokenized.add(tokenize(r.getContent()));
        }
        BM25Index built = BM25Index.build(originals, tokenized);
        log.info("BM25 索引构建完成：文档数={}, avgdl={}, 耗时={}ms",
                built.size(), String.format("%.2f", built.avgdl), System.currentTimeMillis() - t0);
        return built;
    }

    /** jieba 搜索模式分词 + 基本清洗 + 停用词过滤 */
    private List<String> tokenize(String text) {
        if (text == null || text.isBlank()) return Collections.emptyList();
        List<SegToken> segs = segmenter.process(text.toLowerCase(), JiebaSegmenter.SegMode.SEARCH);
        List<String> out = new ArrayList<>(segs.size());
        for (SegToken s : segs) {
            String w = s.word == null ? "" : s.word.trim();
            if (w.isEmpty()) continue;
            if (STOP_WORDS.contains(w)) continue;
            if (!containsAlphaNumOrCjk(w)) continue;
            out.add(w);
        }
        return out;
    }

    private static boolean containsAlphaNumOrCjk(String w) {
        for (int i = 0; i < w.length(); i++) {
            char c = w.charAt(i);
            if (Character.isLetterOrDigit(c)) return true;
            if (c >= 0x4E00 && c <= 0x9FFF) return true; // CJK 统一汉字
        }
        return false;
    }

    private static List<Integer> topKIndices(double[] scores, int k) {
        // 小顶堆，堆顶是当前 top-k 里最小的那个
        PriorityQueue<Integer> pq = new PriorityQueue<>(Comparator.comparingDouble(i -> scores[i]));
        for (int i = 0; i < scores.length; i++) {
            if (pq.size() < k) {
                pq.offer(i);
            } else if (scores[i] > scores[pq.peek()]) {
                pq.poll();
                pq.offer(i);
            }
        }
        List<Integer> arr = new ArrayList<>(pq);
        arr.sort((a, c) -> Double.compare(scores[c], scores[a])); // 按分数降序
        return arr;
    }

    /* ----------------------- BM25 索引结构 ----------------------- */

    private static class BM25Index {
        List<String> originalTexts;
        List<Map<String, Integer>> tfPerDoc;
        Map<String, Integer> df;
        double[] docLengths;
        double avgdl;
        int n;

        int size() { return n; }

        static BM25Index empty() {
            BM25Index i = new BM25Index();
            i.originalTexts = Collections.emptyList();
            i.tfPerDoc = Collections.emptyList();
            i.df = Collections.emptyMap();
            i.docLengths = new double[0];
            i.avgdl = 0;
            i.n = 0;
            return i;
        }

        static BM25Index build(List<String> originals, List<List<String>> tokenized) {
            BM25Index idx = new BM25Index();
            idx.n = tokenized.size();
            idx.originalTexts = originals;
            idx.tfPerDoc = new ArrayList<>(idx.n);
            idx.df = new HashMap<>();
            idx.docLengths = new double[idx.n];
            long totalLen = 0;
            for (int i = 0; i < idx.n; i++) {
                List<String> tokens = tokenized.get(i);
                Map<String, Integer> tf = new HashMap<>();
                for (String t : tokens) tf.merge(t, 1, Integer::sum);
                idx.tfPerDoc.add(tf);
                idx.docLengths[i] = tokens.size();
                totalLen += tokens.size();
                for (String term : tf.keySet()) idx.df.merge(term, 1, Integer::sum);
            }
            idx.avgdl = idx.n > 0 ? (double) totalLen / idx.n : 0.0;
            return idx;
        }

        double[] scoreAll(List<String> qTokens, double k1, double b) {
            double[] scores = new double[n];
            if (n == 0) return scores;
            Map<String, Double> idfCache = new HashMap<>();
            for (String q : qTokens) {
                if (idfCache.containsKey(q)) continue;
                int dfq = df.getOrDefault(q, 0);
                double idf = Math.log((n - dfq + 0.5) / (dfq + 0.5) + 1.0);
                idfCache.put(q, idf);
            }
            for (int i = 0; i < n; i++) {
                Map<String, Integer> tf = tfPerDoc.get(i);
                double dl = docLengths[i];
                double score = 0.0;
                for (String q : qTokens) {
                    Integer f = tf.get(q);
                    if (f == null || f == 0) continue;
                    double idf = idfCache.get(q);
                    double num = f * (k1 + 1);
                    double den = f + k1 * (1 - b + b * (avgdl == 0 ? 0 : dl / avgdl));
                    score += idf * (num / den);
                }
                scores[i] = score;
            }
            return scores;
        }
    }
}
