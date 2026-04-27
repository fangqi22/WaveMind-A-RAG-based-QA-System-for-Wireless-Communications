package com.team.rag.config;

import dev.langchain4j.store.embedding.pinecone.PineconeEmbeddingStore;
import dev.langchain4j.store.embedding.pinecone.PineconeServerlessIndexConfig;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * Pinecone 向量存储配置，生产级向量数据库。
 *
 * <p>注意：LangChain4j 0.35.0 的 {@link PineconeEmbeddingStore} 在构造时会同步调用
 * {@code listIndexes()} 验证索引是否存在，这意味着 Spring 启动阶段就会发出一次 HTTPS
 * 请求到 {@code api.pinecone.io}。该连接在 GFW、公司代理、或网络抖动下很容易出现
 * {@code Connection reset}，进而让整个 Spring 上下文起不来。
 *
 * <p>为此在这里加了 3 次指数退避重试；若最终仍失败，给出明确的排错提示（而不是
 * 一个没有任何 message 的 {@code PineconeUnmappedHttpException: null}）。
 */
@Slf4j
@Configuration
public class PineconeConfig {

    /** Pinecone 启动连接最大重试次数 */
    private static final int MAX_ATTEMPTS = 3;

    /** 基础退避（毫秒），实际等待时间 = BASE_BACKOFF_MS * attempt */
    private static final long BASE_BACKOFF_MS = 2000L;

    /**
     * 当前 embedding 模型的输出维度，必须与 Pinecone 索引维度严格一致。
     *
     * <p>对照表：
     * <ul>
     *   <li>阿里 text-embedding-v3 / v4 → 1024（当前值）</li>
     *   <li>OpenAI text-embedding-3-small → 1536</li>
     *   <li>MiniMax embo-01 → 1536</li>
     *   <li>本地 AllMiniLM-L6-v2 → 384</li>
     * </ul>
     *
     * <p>该值只在索引不存在、需要自动创建时生效；如果 Pinecone 里索引已存在，这个值会被忽略。
     * 但强烈建议保持与实际模型一致，避免以后在新环境部署时误创错误维度的索引。
     */
    private static final int EMBEDDING_DIMENSION = 1024;

    @Value("${pinecone.api-key}")
    private String pineconeApiKey;

    @Value("${pinecone.index}")
    private String pineconeIndex;

    @Value("${pinecone.region}")
    private String pineconeRegion;

    @Value("${pinecone.namespace}")
    private String pineconeNamespace;

    @Bean
    public PineconeEmbeddingStore pineconeEmbeddingStore() {
        Exception lastException = null;

        for (int attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
            try {
                log.info("正在连接 Pinecone（第 {}/{} 次），index={}, region={}, namespace={}",
                        attempt, MAX_ATTEMPTS, pineconeIndex, pineconeRegion, pineconeNamespace);

                PineconeEmbeddingStore store = PineconeEmbeddingStore.builder()
                        .apiKey(pineconeApiKey)
                        .index(pineconeIndex)
                        .nameSpace(pineconeNamespace)
                        // 自动创建 Index（若不存在）。注意：LangChain4j 0.35.0 会同步
                        // 调用 listIndexes() 验证，这里失败就会抛 SocketException。
                        .createIndex(PineconeServerlessIndexConfig.builder()
                                .cloud("AWS")
                                .region(pineconeRegion)
                                .dimension(EMBEDDING_DIMENSION)
                                .build())
                        .build();

                log.info("Pinecone 连接成功，index={}, namespace={}", pineconeIndex, pineconeNamespace);
                return store;

            } catch (Exception e) {
                lastException = e;
                String rootMsg = rootCauseMessage(e);
                log.warn("Pinecone 连接失败（第 {}/{} 次）：{}", attempt, MAX_ATTEMPTS, rootMsg);

                if (attempt < MAX_ATTEMPTS) {
                    long wait = BASE_BACKOFF_MS * attempt;
                    log.info("等待 {} ms 后重试...", wait);
                    try {
                        Thread.sleep(wait);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        break;
                    }
                }
            }
        }

        // 3 次都失败，抛一个信息量丰富的异常。Spring 会把它打印出来，用户能对着清单排错。
        String root = rootCauseMessage(lastException);
        String msg = "无法连接 Pinecone API（已重试 " + MAX_ATTEMPTS + " 次）。底层错误：" + root + "\n"
                + "\n常见原因：\n"
                + "  1) 本地网络无法直连 api.pinecone.io（GFW / 公司防火墙 / DNS 污染）\n"
                + "  2) 未配置 HTTPS 代理，但实际网络环境需要走代理\n"
                + "  3) PINECONE_API_KEY 无效或已过期\n"
                + "  4) Pinecone 服务临时不可用\n"
                + "\n排错步骤：\n"
                + "  a) 本机 curl 检查连通性：\n"
                + "     curl -v https://api.pinecone.io/indexes -H \"Api-Key: $PINECONE_API_KEY\"\n"
                + "  b) 若 curl 也 reset/timeout，配置代理后重启应用，例如：\n"
                + "     -Dhttps.proxyHost=127.0.0.1 -Dhttps.proxyPort=7890\n"
                + "     -Dhttp.proxyHost=127.0.0.1  -Dhttp.proxyPort=7890\n"
                + "  c) 如果用的是 Clash / V2Ray / 公司代理，先确保代理允许访问 *.pinecone.io\n"
                + "  d) 确认 application.properties 里的 pinecone.api-key / index / region 与 Pinecone 控制台一致";

        throw new IllegalStateException(msg, lastException);
    }

    /** 展开 caused-by 链，拿到最根本的那条错误信息（通常是 SocketException / UnknownHostException 等） */
    private static String rootCauseMessage(Throwable t) {
        if (t == null) return "unknown";
        Throwable cur = t;
        while (cur.getCause() != null && cur.getCause() != cur) {
            cur = cur.getCause();
        }
        String type = cur.getClass().getSimpleName();
        String m = cur.getMessage();
        return (m == null || m.isBlank()) ? type : type + ": " + m;
    }
}
