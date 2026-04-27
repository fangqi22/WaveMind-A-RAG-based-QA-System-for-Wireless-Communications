package com.team.rag.config;

import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import java.time.Duration;

/**
 * Embedding 模型配置。
 *
 * <p>走阿里百炼（DashScope）的 OpenAI 兼容端点，当前使用 text-embedding-v4（1024 维）。
 *
 * <p>实际返回给 Spring 容器的不是原始 {@link OpenAiEmbeddingModel}，而是被
 * {@link BatchingEmbeddingModel} 包装过的版本：DashScope embedding 接口硬性限制
 * 单次请求最多 {@code rag.embedding.max-batch-size}（默认 10）条，装饰器负责自动
 * 把大批量的 {@code embedAll()} 调用拆分成若干小批。
 *
 * <p>历史：
 * <ol>
 *   <li>最初这里用 {@code AllMiniLmL6V2QuantizedEmbeddingModel}（本地 384 维），
 *       切换到 DashScope 后不再使用；</li>
 *   <li>直接使用 {@code OpenAiEmbeddingModel} 后，上传长文档会命中 DashScope
 *       "batch size &gt; 10" 错误，于是加了 {@code BatchingEmbeddingModel} 装饰器。</li>
 * </ol>
 *
 * <p>如果想切回本地 AllMiniLM 模型（离线 / 省钱），把这个类替换回
 * {@code return new AllMiniLmL6V2QuantizedEmbeddingModel();}，并记得同步调整
 * Pinecone 索引维度为 384，且不需要批量装饰（本地模型没有 batch 限制）。
 */
@Slf4j
@Configuration
public class EmbeddingConfig {

    /** DashScope / OpenAI 兼容 API Key（application.properties 里由 DASHSCOPE_API_KEY 注入） */
    @Value("${langchain4j.openai.api-key}")
    private String apiKey;

    /** DashScope OpenAI 兼容端点：https://dashscope.aliyuncs.com/compatible-mode/v1 */
    @Value("${langchain4j.openai.base-url}")
    private String baseUrl;

    /** embedding 模型名，例如 text-embedding-v3 / text-embedding-v4 */
    @Value("${langchain4j.openai.embedding-model.model-name}")
    private String modelName;

    /** 单次 embedAll 调用允许的最大文本数。DashScope 上限为 10。 */
    @Value("${rag.embedding.max-batch-size:10}")
    private int maxBatchSize;

    @Bean
    public EmbeddingModel embeddingModel() {
        log.info("初始化 Embedding 模型：baseUrl={}, model={}, maxBatchSize={}",
                baseUrl, modelName, maxBatchSize);

        OpenAiEmbeddingModel realModel = OpenAiEmbeddingModel.builder()
                .apiKey(apiKey)
                .baseUrl(baseUrl)
                .modelName(modelName)
                // 超时宽松一点：embedding 本身快，但网络抖动时给点余地
                .timeout(Duration.ofSeconds(30))
                // 调试期先打开日志，确认确实走的是 DashScope / text-embedding-v4
                // 生产环境可以关掉避免日志量过大
                .logRequests(false)
                .logResponses(false)
                .build();

        // 关键：包装一层批量切分，规避 DashScope 单次 ≤ 10 条的限制
        return new BatchingEmbeddingModel(realModel, maxBatchSize);
    }
}
