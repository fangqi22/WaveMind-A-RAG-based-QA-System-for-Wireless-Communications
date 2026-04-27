package com.team.rag.config;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.output.Response;
import lombok.extern.slf4j.Slf4j;

import java.util.ArrayList;
import java.util.List;

/**
 * EmbeddingModel 装饰器：把一次大批量的 {@link #embedAll(List)} 调用，切成若干个
 * {@code ≤ maxBatchSize} 的小批顺序调用底层模型，然后合并结果返回。
 *
 * <p>动机：阿里百炼 DashScope 的 embedding 接口（text-embedding-v3 / v4）硬性限制
 * 单次请求最多 10 条输入，超过就返回：
 * <pre>&lt;400&gt; InternalError.Algo.InvalidParameter: batch size is invalid,
 *   it should not be larger than 10.: input.contents</pre>
 * LangChain4j 0.35 的 {@code OpenAiEmbeddingModel} 并没有自动分批，
 * 一个 PDF 切出十几个 chunk 就会直接踩雷。
 *
 * <p>这个装饰器对业务代码完全透明：
 *   {@code DocumentService}、{@code SemanticSplitter} 等调用点看到的依然是
 *   普通的 {@code EmbeddingModel}，内部自动按 {@code maxBatchSize} 分批。
 *
 * <p>如果以后切到单次批量更大（或更小）的供应商，只需要改 {@code maxBatchSize}。
 */
@Slf4j
public class BatchingEmbeddingModel implements EmbeddingModel {

    private final EmbeddingModel delegate;
    private final int maxBatchSize;

    public BatchingEmbeddingModel(EmbeddingModel delegate, int maxBatchSize) {
        if (delegate == null) {
            throw new IllegalArgumentException("delegate EmbeddingModel must not be null");
        }
        if (maxBatchSize <= 0) {
            throw new IllegalArgumentException("maxBatchSize must be > 0, got " + maxBatchSize);
        }
        this.delegate = delegate;
        this.maxBatchSize = maxBatchSize;
    }

    @Override
    public Response<List<Embedding>> embedAll(List<TextSegment> segments) {
        if (segments == null || segments.isEmpty()) {
            return Response.from(List.of());
        }

        // 一批之内直接透传，避免无谓的拆分开销和日志
        if (segments.size() <= maxBatchSize) {
            return delegate.embedAll(segments);
        }

        int total = segments.size();
        int batchCount = (total + maxBatchSize - 1) / maxBatchSize;
        log.info("Embedding 批量拆分：{} 条 → 切成 {} 批（每批 ≤ {} 条）",
                total, batchCount, maxBatchSize);

        List<Embedding> merged = new ArrayList<>(total);
        int batchIdx = 0;

        for (int from = 0; from < total; from += maxBatchSize) {
            int to = Math.min(from + maxBatchSize, total);
            List<TextSegment> sub = segments.subList(from, to);
            batchIdx++;

            try {
                Response<List<Embedding>> resp = delegate.embedAll(sub);
                List<Embedding> part = resp.content();
                merged.addAll(part);
                log.debug("  批 {}/{}：[{}..{}) 共 {} 条 embedding 返回",
                        batchIdx, batchCount, from, to, part.size());
            } catch (RuntimeException e) {
                // 把出错的批次信息带上，便于定位是哪一段文本把服务端搞炸（过长 / 特殊字符 / ...）
                log.error("Embedding 批 {}/{} 失败（segments [{}..{})，共 {} 条）：{}",
                        batchIdx, batchCount, from, to, sub.size(), e.getMessage());
                throw e;
            }
        }

        // TokenUsage 合并比较繁琐（且 LangChain4j 版本间构造器有差异），直接不透传
        // —— 业务层也基本不依赖 embedding 的 token 计数
        return Response.from(merged);
    }

    @Override
    public int dimension() {
        return delegate.dimension();
    }
}
