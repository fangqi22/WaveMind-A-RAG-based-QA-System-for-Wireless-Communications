package com.team.rag.service;

import com.team.rag.bean.EvalResultResponse;
import com.team.rag.memory.ChatMemoryContext;
import com.team.rag.memory.ChatMemoryService;
import com.team.rag.util.BM25Retriever;
import com.team.rag.util.QueryRewriter;
import com.team.rag.util.RrfFuser;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.StreamingResponseHandler;
import dev.langchain4j.model.chat.StreamingChatLanguageModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.pinecone.PineconeEmbeddingStore;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;
import reactor.core.scheduler.Schedulers;

import java.time.Duration;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;

/**
 * RAG 问答服务：
 *   1. 加载会话记忆（已压缩摘要 + 最近 N 轮原始对话）
 *   2. 查询重写（利用历史把指代/省略的当前提问改写为独立查询）
 *   3. 混合检索：BM25 关键词检索 + 向量语义检索
 *   4. RRF 融合（Reciprocal Rank Fusion）
 *   5. 拼接 prompt（摘要 + 近期对话 + 检索上下文 + 用户原问题）
 *   6. 流式输出答案，结束后把这轮对话写回记忆，并在必要时触发摘要压缩
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class RagQAService {

    private final BM25Retriever bm25Retriever;
    private final EmbeddingModel embeddingModel;
    private final PineconeEmbeddingStore pineconeEmbeddingStore;
    private final StreamingChatLanguageModel streamingChatModel;
    private final RrfFuser rrfFuser;
    private final QueryRewriter queryRewriter;
    private final ChatMemoryService chatMemoryService;

    @Value("${rag.hybrid-retrieval.vector-top-k}")
    private Integer vectorTopK;

    @Value("${rag.vector-retrieval.min-score}")
    private Double vectorMinScore;

    @Value("${rag.hybrid-retrieval.final-top-k}")
    private Integer finalTopK;

    /** 流式首 token / token 间隔超时；默认 30s，推理型模型至少留够思考时间 */
    @Value("${rag.stream.first-token-timeout-sec:30}")
    private int streamFirstTokenTimeoutSec;

    public Flux<String> qa(String query, Long memoryId) {
        log.info("开始 RAG 混合检索问答，查询词：{}，对话ID：{}", query, memoryId);

        // 1. 加载会话上下文
        ChatMemoryContext ctx = chatMemoryService.loadContext(memoryId);

        // 2. 查询重写（空历史时透传）
        String rewrittenQuery = queryRewriter.rewrite(query, ctx);

        // 3. 混合检索：BM25 + 向量，各出 topK
        List<TextSegment> bm25Segments = bm25Retriever.retrieve(rewrittenQuery);
        List<TextSegment> vectorSegments = vectorRetrieve(rewrittenQuery);

        // 4. RRF 融合
        List<TextSegment> finalSegments = rrfFuser.fuse(
                List.of(bm25Segments, vectorSegments), finalTopK);

        // 5. 构造 prompt
        String prompt;
        if (finalSegments.isEmpty()) {
            log.warn("混合检索未命中任何相关片段，让大模型礼貌说明未找到答案");
            prompt = buildPromptNoContext(query, ctx);
        } else {
            log.info("RRF 融合后用于回答的片段数：{}", finalSegments.size());
            prompt = buildPrompt(query, ctx, finalSegments);
        }

        // 6. 流式输出 + 回写记忆
        StringBuilder answerBuf = new StringBuilder();
        // 用单元素数组做跨 lambda 的可变标志：出错时不要把半成品写进 memory
        final boolean[] hadError = {false};

        return streamFlux(prompt)
                .doOnNext(answerBuf::append)
                // 关键：兜住 LLM 抛出的任何异常（MiniMax 529 overloaded / 400 / 网络中断 / ...）
                // 转成一条对用户可读的提示再发出去，避免整条 Flux 变成 HTTP 500
                .onErrorResume(err -> {
                    hadError[0] = true;
                    answerBuf.setLength(0); // 丢弃半截 token，不污染 memory
                    String friendly = friendlyLlmError(err);
                    log.warn("流式 LLM 错误已兜底为提示语：{}", rootCauseMessage(err));
                    return Flux.just(friendly);
                })
                .doFinally(signalType -> {
                    // 无论是正常完成、超时兜底、客户端取消，都把这轮对话落到记忆里。
                    // 出错情况（hadError=true）下只记 user 问、不记错误提示作为 assistant 回答，
                    // 避免后续问答把错误信息当作上下文复用。
                    // 注意：appendAssistant 可能触发摘要压缩（阻塞式 LLM 调用），
                    // 放到 boundedElastic 避免占用 WebFlux 事件循环
                    Schedulers.boundedElastic().schedule(() -> {
                        try {
                            chatMemoryService.appendUser(memoryId, query);
                            if (!hadError[0] && answerBuf.length() > 0) {
                                chatMemoryService.appendAssistant(memoryId, answerBuf.toString());
                            }
                        } catch (Exception e) {
                            log.warn("写入会话记忆失败（不影响本次问答）：{}", e.getMessage());
                        }
                    });
                });
    }

    /**
     * 把 LLM 调用异常翻译成一条对终端用户友好的中文提示。
     *
     * 典型场景：
     *   - MiniMax 529 overloaded → "大模型服务当前繁忙，请稍后重试"
     *   - 429 rate-limit           → "调用过于频繁，请稍等后再试"
     *   - 4xx 身份/参数错误         → "大模型配置错误，请联系管理员"
     *   - 网络 / 其它异常            → "大模型调用失败：具体原因"
     */
    private String friendlyLlmError(Throwable err) {
        String msg = err.getMessage();
        if (msg == null) msg = "";
        String lower = msg.toLowerCase();
        if (lower.contains("overloaded_error") || msg.contains("529") || lower.contains("overloaded")) {
            return "【提示】大模型服务当前繁忙（MiniMax 返回 529 overloaded），请稍后重试。" +
                    "若需更稳定响应，可参考 MiniMax 极速版套餐切换 highspeed 模型。";
        }
        if (lower.contains("rate_limit") || msg.contains("429") || lower.contains("too many requests")) {
            return "【提示】调用过于频繁已触发限流，请稍等后再试。";
        }
        if (msg.contains("401") || lower.contains("unauthorized") || lower.contains("invalid api key")) {
            return "【提示】大模型鉴权失败，请检查 MINIMAX_API_KEY 是否正确。";
        }
        if (msg.contains("400") || lower.contains("bad request")) {
            return "【提示】大模型请求被拒（400），可能是 prompt 超长或参数不合法。";
        }
        // 兜底：返回 root cause 简述，方便用户截图反馈
        return "【提示】大模型调用失败：" + rootCauseMessage(err) + "。请稍后重试。";
    }

    /* --------------- 评测专用接口（同步，返回 answer + contexts） --------------- */

    /**
     * 评测接口：与 qa() 使用相同的检索和 prompt 逻辑，但同步阻塞等待完整答案。
     * 不写入会话记忆，避免污染正常对话历史。
     *
     * @param query 评测问题
     * @return 完整答案 + 检索到的 context 列表
     */
    public EvalResultResponse qaEval(String query) {
        log.info("[EVAL] 开始评测问答，query: {}", query);

        // 复用相同的检索 + RRF 逻辑（不使用会话记忆，避免对话历史干扰评测）
        String rewrittenQuery = query; // 评测时不做 query rewrite，保持问题原始语义
        List<TextSegment> bm25Segments = bm25Retriever.retrieve(rewrittenQuery);
        List<TextSegment> vectorSegments = vectorRetrieve(rewrittenQuery);
        List<TextSegment> finalSegments = rrfFuser.fuse(
                List.of(bm25Segments, vectorSegments), finalTopK);

        List<String> contexts = finalSegments.stream()
                .map(TextSegment::text)
                .collect(Collectors.toList());

        // 构造 prompt（不带历史记忆）
        String prompt = finalSegments.isEmpty()
                ? buildPromptNoContext(query, null)
                : buildPrompt(query, null, finalSegments);

        // 用 CompletableFuture 将流式输出转为同步阻塞
        CompletableFuture<String> future = new CompletableFuture<>();
        StringBuilder answerBuf = new StringBuilder();

        streamingChatModel.generate(prompt, new dev.langchain4j.model.StreamingResponseHandler<AiMessage>() {
            @Override
            public void onNext(String token) {
                answerBuf.append(token);
            }
            @Override
            public void onComplete(dev.langchain4j.model.output.Response<AiMessage> response) {
                future.complete(answerBuf.toString());
            }
            @Override
            public void onError(Throwable error) {
                future.completeExceptionally(error);
            }
        });

        String answer;
        try {
            answer = future.get(120, TimeUnit.SECONDS);
        } catch (Exception e) {
            log.error("[EVAL] 评测问答失败，query: {}", query, e);
            answer = "ERROR: " + e.getMessage();
        }

        log.info("[EVAL] 完成，contexts数: {}，answer长度: {}", contexts.size(), answer.length());
        return new EvalResultResponse(answer, contexts);
    }

    /* --------------- 流式桥接 --------------- */

    private Flux<String> streamFlux(String prompt) {
        log.info("调用流式大模型，prompt 长度：{}", prompt.length());
        long t0 = System.currentTimeMillis();
        // 用数组做跨 lambda 的可变计数（token 数 / 首 token 时延）
        final long[] firstTokenAt = {0};
        final int[] tokenCount = {0};

        return Flux.<String>create(sink -> {
            streamingChatModel.generate(prompt,
                    new StreamingResponseHandler<AiMessage>() {
                        @Override
                        public void onNext(String token) {
                            if (tokenCount[0] == 0) {
                                firstTokenAt[0] = System.currentTimeMillis();
                                log.info("流式首 token 到达，延迟 {}ms", firstTokenAt[0] - t0);
                            }
                            tokenCount[0]++;
                            sink.next(token);
                        }

                        @Override
                        public void onComplete(Response<AiMessage> response) {
                            log.info("流式输出完成（onComplete），共 {} 个 token，耗时 {}ms",
                                    tokenCount[0], System.currentTimeMillis() - t0);
                            sink.complete();
                        }

                        @Override
                        public void onError(Throwable error) {
                            log.error("流式输出错误，已吐出 {} 个 token", tokenCount[0], error);
                            sink.error(error);
                        }
                    });
        })
        // 首 token 超时：给推理模型 30s 足够的思考 + 首 token 时间
        // 两个 token 之间的空档：10s，避免服务端卡死
        .timeout(Duration.ofSeconds(streamFirstTokenTimeoutSec),
                 Flux.defer(() -> {
                     log.warn("流式输出超时：首 token / token 间隔超过阈值，返回空流。" +
                             " 可检查：(1) MiniMax API 是否 429 / 限流；(2) prompt 是否过长导致首 token 慢；" +
                             " (3) 网络连通性。");
                     return Flux.empty();
                 }));
    }

    /* --------------- 向量检索 --------------- */

    /**
     * 向量语义检索。
     *
     * <p>这一步依赖两个外部服务：
     *   1) MiniMax embo-01 向量化（HTTP）；
     *   2) Pinecone 数据面 search（gRPC over HTTPS）。
     *
     * <p>在 GFW / 公司网络 / Pinecone 冷连接场景下，这两步都可能出现
     * {@code SslHandshakeTimeout}、{@code StatusRuntimeException UNAVAILABLE} 等
     * 不可控错误。之前的实现没有兜底，一抛就冒泡到 Spring 变成 HTTP 500，前端完全看不到提示。
     *
     * <p>这里改为：任何异常都吃掉、打 WARN，返回空列表。BM25 仍然独立工作，
     * RAG 降级为"纯关键词检索"模式——对于有明确英文关键词的查询（比如 cyclic prefix）
     * 仍能回答出合理结果，而不是整个请求挂掉。
     */
    private List<TextSegment> vectorRetrieve(String query) {
        log.info("开始向量语义检索，查询词：{}，返回前 {} 条，最小相似度：{}", query, vectorTopK, vectorMinScore);
        try {
            Embedding queryEmbedding = embeddingModel.embed(query).content();
            EmbeddingSearchRequest request = EmbeddingSearchRequest.builder()
                    .queryEmbedding(queryEmbedding)
                    .maxResults(vectorTopK)
                    .minScore(vectorMinScore)
                    .build();
            List<TextSegment> results = pineconeEmbeddingStore.search(request).matches().stream()
                    .map(match -> match.embedded())
                    .collect(Collectors.toList());
            log.info("向量检索完成，命中 {} 条", results.size());
            return results;
        } catch (Exception e) {
            // 不是让 BM25 也一起死——向量那路挂了就让向量挂，RRF 会退化为单路排序
            log.warn("向量检索失败，降级为只用 BM25。根因：{}", rootCauseMessage(e));
            return Collections.emptyList();
        }
    }

    /** 展开 caused-by 链到最底层，避免上层框架包装掉原始错误信息 */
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

    /* --------------- Prompt 构造 --------------- */

    private String buildPrompt(String query, ChatMemoryContext ctx, List<TextSegment> segments) {
        StringBuilder sb = new StringBuilder();
        sb.append("你是团队知识库问答助手。请基于下方「知识库内容」用中文回答用户问题。\n")
          .append("规则：\n")
          .append("1. 知识库内容可能是英文，只要与问题语义相关，请翻译/归纳后用中文作答，不要因语言差异拒答。\n")
          .append("   例如：用户问\"循环前缀\"，知识库里写的是 cyclic prefix / CP，这就是同一个概念。\n")
          .append("2. 以知识库内容为事实依据，可以对其进行组织、串讲、解释背景，但不要编造知识库里不存在的数字、名称或结论。\n")
          .append("3. 只有当知识库内容与问题完全无关时，才回复\"知识库中未找到相关答案\"。\n")
          .append("4. 答案结构清晰，必要时分点；对专业术语给出中英文对照，方便检索回原文。\n\n");

        if (ctx != null && !ctx.isEmpty()) {
            if (ctx.getSummary() != null && !ctx.getSummary().isBlank()) {
                sb.append("【历史对话摘要】\n").append(ctx.getSummary()).append("\n\n");
            }
            if (ctx.getRecentTurns() != null && !ctx.getRecentTurns().isEmpty()) {
                sb.append("【近期对话】\n").append(ctx.historyAsText()).append("\n\n");
            }
        }

        sb.append("【知识库内容】\n");
        for (int i = 0; i < segments.size(); i++) {
            sb.append(i + 1).append("、").append(segments.get(i).text()).append("\n");
        }
        sb.append("\n【用户问题】").append(query);
        return sb.toString();
    }

    private String buildPromptNoContext(String query, ChatMemoryContext ctx) {
        StringBuilder sb = new StringBuilder();
        sb.append("知识库中暂未检索到相关内容。请礼貌告知用户\"知识库中未找到相关答案\"，\n")
          .append("若问题属于通用常识你可以简要回答，但不要编造与团队知识库相关的具体细节。\n\n");
        if (ctx != null && !ctx.isEmpty()) {
            if (ctx.getSummary() != null && !ctx.getSummary().isBlank()) {
                sb.append("【历史对话摘要】\n").append(ctx.getSummary()).append("\n\n");
            }
            if (ctx.getRecentTurns() != null && !ctx.getRecentTurns().isEmpty()) {
                sb.append("【近期对话】\n").append(ctx.historyAsText()).append("\n\n");
            }
        }
        sb.append("【用户问题】").append(query);
        return sb.toString();
    }
}
