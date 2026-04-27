package com.team.rag.util;

import dev.langchain4j.data.segment.TextSegment;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.util.*;
import java.util.stream.Collectors;

/**
 * Reciprocal Rank Fusion（RRF）融合器
 *
 * 对 N 路有序检索结果按 rank-based 的方式融合：
 *     score(d) = Σ_i 1 / (k + rank_i(d))
 * 其中 rank 从 1 开始；未出现在某一路结果的文档，该路贡献 0。
 *
 * 相对于"分数加权求和"，RRF 不依赖各路分数量纲可比性（BM25 分数 vs cosine 相似度不在一个刻度），
 * 天然偏向被多路都排在中上游的"共识文档"，能压住单路错召。
 *
 * 参考：Cormack, Clarke, Büttcher (SIGIR 2009), "Reciprocal rank fusion outperforms condorcet
 * and individual rank learning methods"。经验 k=60。
 */
@Slf4j
@Component
public class RrfFuser {

    @Value("${rag.hybrid-retrieval.rrf-k:60}")
    private int defaultK;

    /** 诊断日志里每个候选展示的预览字符数 */
    @Value("${rag.hybrid-retrieval.debug-preview-chars:120}")
    private int previewChars;

    /** 诊断日志里最多展示多少个去重后的候选 */
    @Value("${rag.hybrid-retrieval.debug-max-candidates:20}")
    private int debugMaxCandidates;

    /**
     * 融合多路排序列表
     *
     * @param rankedLists 各路检索结果（按相关性从高到低）
     * @param topK        返回前 K 条
     * @return 融合后去重 & 排序的 TextSegment 列表
     */
    public List<TextSegment> fuse(List<List<TextSegment>> rankedLists, int topK) {
        return fuse(rankedLists, topK, defaultK);
    }

    public List<TextSegment> fuse(List<List<TextSegment>> rankedLists, int topK, int k) {
        if (rankedLists == null || rankedLists.isEmpty()) return Collections.emptyList();

        Map<String, Double> scoreMap = new LinkedHashMap<>();
        Map<String, TextSegment> segMap = new HashMap<>();

        for (List<TextSegment> list : rankedLists) {
            if (list == null) continue;
            int rank = 1;
            for (TextSegment seg : list) {
                String key = dedupeKey(seg);
                double contribution = 1.0 / (k + rank);
                scoreMap.merge(key, contribution, Double::sum);
                segMap.putIfAbsent(key, seg);
                rank++;
            }
        }

        // 先把全部候选（不仅 topK）按分数排好，用于诊断日志
        List<Map.Entry<String, Double>> allRanked = scoreMap.entrySet().stream()
                .sorted((a, b) -> Double.compare(b.getValue(), a.getValue()))
                .toList();

        List<Map.Entry<String, Double>> ordered = allRanked.stream()
                .limit(Math.max(1, topK))
                .toList();

        // 诊断日志：把所有候选的预览都打出来，便于判断"真正相关的段落是否存在但排名太靠后"
        if (log.isInfoEnabled()) {
            int showN = Math.min(debugMaxCandidates, allRanked.size());
            log.info("RRF 融合：{} 路输入，去重后 {} 条候选，返回 top {}（以下列出前 {} 条候选预览）",
                    rankedLists.size(), scoreMap.size(), ordered.size(), showN);
            for (int i = 0; i < showN; i++) {
                Map.Entry<String, Double> e = allRanked.get(i);
                String preview = previewOf(e.getKey(), previewChars);
                boolean picked = i < ordered.size();
                log.info("  {}#{} rrf={} preview=[{}]",
                        picked ? "★" : " ",
                        i + 1,
                        String.format("%.6f", e.getValue()),
                        preview);
            }
        }

        return ordered.stream().map(e -> segMap.get(e.getKey())).collect(Collectors.toList());
    }

    private static String previewOf(String text, int n) {
        if (text == null) return "";
        String flat = text.replaceAll("\\s+", " ").trim();
        return flat.length() <= n ? flat : flat.substring(0, n) + "...";
    }

    /** 以片段原文作为去重 key（同一 chunk 在 BM25 / 向量两路出现时认为是同一文档） */
    private String dedupeKey(TextSegment seg) {
        return seg.text();
    }
}
