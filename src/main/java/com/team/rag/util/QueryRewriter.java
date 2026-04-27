package com.team.rag.util;

import com.team.rag.memory.ChatMemoryContext;
import dev.langchain4j.model.chat.ChatLanguageModel;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 查询重写：根据对话历史把用户的当前提问改写成一个语义完整、脱离上下文也能理解的独立检索查询。
 *
 * 设计原则：
 *   - 历史为空 -> 直接返回原始 query，避免无意义 LLM 调用
 *   - 大模型失败或返回异常（空串 / 过长 / 拒答） -> 降级为原始 query
 *   - 兼容"推理模型"（MiniMax-M2 / DeepSeek-R1 / QwQ 等）的 &lt;think&gt; 思维链输出
 *   - 兼容 JSON / 纯文本两种响应格式
 *   - 日志对 raw 响应做截断，避免一次失败就刷掉半屏控制台
 *
 * 提示词按 {@code rag.query-rewrite.prompt-version} 切换（v1 / v2），便于 A/B 对比。
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class QueryRewriter {

    private final ChatLanguageModel chatModel;

    /** 推理模型的思维链标签 &lt;think&gt;...&lt;/think&gt;，支持 &lt;thinking&gt; 变体、跨行匹配 */
    private static final Pattern THINK_TAG = Pattern.compile(
            "<\\s*think(?:ing)?\\s*>[\\s\\S]*?<\\s*/\\s*think(?:ing)?\\s*>",
            Pattern.CASE_INSENSITIVE);

    /** 未闭合的 &lt;think&gt;：截断到它之前（模型把 think 段吐了一半就被截断的兜底） */
    private static final Pattern THINK_OPEN = Pattern.compile(
            "<\\s*think(?:ing)?\\s*>[\\s\\S]*$",
            Pattern.CASE_INSENSITIVE);

    /** 尝试从响应里抓 JSON 对象里的 rewritten_query 字段 */
    private static final Pattern JSON_REWRITE = Pattern.compile(
            "\"rewritten_query\"\\s*:\\s*\"((?:\\\\\"|[^\"])+)\"",
            Pattern.CASE_INSENSITIVE);

    /** 常见前缀清洗，例如 "改写后的查询:" */
    private static final Pattern LABEL_PREFIX = Pattern.compile(
            "^(改写后的?(?:独立)?查询|改写结果|查询|rewritten[_ ]?query)\\s*[:：]\\s*",
            Pattern.CASE_INSENSITIVE);

    /** 中文指代 / 省略触发词：命中才走 LLM 改写 */
    private static final Pattern CN_REFERENCE = Pattern.compile(
            "它|他|她|这|那|这个|那个|这些|那些|此|其|前述|上述|上面|前面|前文|刚才|之前|这种|该");

    /**
     * 中文序数指代："第五种方法"、"第二个"、"第三点" 等。
     * 这类短语本身是"自包含"的普通字面，但意义完全依赖历史（"第五"相对于哪份列举？）。
     * 匹配 "第" 后跟至少一个 中文数字 / 阿拉伯数字，长度 1-4 位（第二十五种 也能覆盖到）。
     */
    private static final Pattern CN_ORDINAL_REFERENCE = Pattern.compile(
            "第[一二三四五六七八九十百千万零两\\d]{1,4}");

    /** 英文指代 / 省略触发词 */
    private static final Pattern EN_REFERENCE = Pattern.compile(
            "\\b(it|its|this|that|these|those|the one|above|previous|former|aforementioned)\\b",
            Pattern.CASE_INSENSITIVE);

    /** 英文序数指代：first / second / ... / tenth，以及 1st / 2nd / ... / 99th */
    private static final Pattern EN_ORDINAL_REFERENCE = Pattern.compile(
            "\\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth"
                    + "|\\d+(st|nd|rd|th))\\b",
            Pattern.CASE_INSENSITIVE);

    /** 改写 prompt 的版本号：v1 = 原始纯文本约束；v2 = JSON 强约束（默认） */
    @Value("${rag.query-rewrite.prompt-version:v2}")
    private String promptVersion;

    /** 是否在 DEBUG 日志里打印 LLM 原始响应（已截断） */
    @Value("${rag.query-rewrite.log-raw:true}")
    private boolean logRaw;

    /**
     * 改写查询
     *
     * @param query 用户原始提问
     * @param ctx   会话上下文（摘要 + 最近对话）
     * @return 改写后的独立查询；失败或无需改写时返回原 query
     */
    public String rewrite(String query, ChatMemoryContext ctx) {
        if (query == null || query.isBlank()) return query;
        if (ctx == null || ctx.isEmpty()) {
            log.debug("无历史上下文，查询重写跳过");
            return query;
        }
        // 短路 1：原问题里没有指代/省略词，视作自包含，直接透传，不做 LLM 调用
        if (!needsRewrite(query)) {
            log.debug("查询自包含（无指代词），查询重写跳过：{}", query);
            return query;
        }

        String prompt = buildPrompt(query, ctx);
        try {
            String raw = chatModel.generate(prompt);
            if (logRaw) {
                log.debug("查询重写 LLM 原始响应（截断）=[{}]", truncate(raw, 200));
            }

            String rewritten = sanitize(raw);
            // 防御性校验：空串 / 过长 / LLM 拒答 -> 降级
            if (rewritten == null
                    || rewritten.isEmpty()
                    || rewritten.length() > Math.max(256, query.length() * 10)
                    || (rewritten.contains("抱歉") && rewritten.contains("无法"))) {
                log.warn("查询重写结果异常，降级使用原查询。原查询=[{}]，改写（截断）=[{}]",
                        query, truncate(rewritten == null ? raw : rewritten, 200));
                return query;
            }

            // 短路 2：语言被改写"翻译"掉了（原英文变中文 / 原中文变英文），
            // 这会让 BM25 完全失效、向量召回质量下降。判定到直接降级为原查询。
            if (languageFlipped(query, rewritten)) {
                log.warn("查询重写疑似发生语言翻译，降级使用原查询。原=[{}]，改写=[{}]",
                        query, rewritten);
                return query;
            }

            log.info("查询重写成功 [{}]：原查询=[{}] -> 改写=[{}]", promptVersion, query, rewritten);
            return rewritten;
        } catch (Exception e) {
            log.warn("查询重写调用失败，降级使用原查询：{}", e.getMessage());
            return query;
        }
    }

    /**
     * 启发式判断：查询里是否包含需要借助历史才能解析的指代词/省略词。
     *   - 中文指代：它 / 这 / 那 / 刚才 / 上面 / 上述 / 该 ...
     *   - 英文指代：it / this / that / above / previous / aforementioned ...
     *   - 中文序数：第五种方法 / 第二个 / 第三点 ...（历史问答里列举了 N 条才有意义）
     *   - 英文序数：first / fifth / 2nd / 10th ...
     *
     * 踩坑记录：以前只匹配"代词"，结果 "第五种方法有什么参考论文？" 被判为自包含，
     * 原样丢给 BM25/向量检索 → 0 命中 + 向量召回严重漂移。序数词虽然字面自包含，
     * 但意义完全依赖历史（第五个 = 上面哪份列举的第 5 项？），必须走 LLM 改写。
     *
     * 没有命中任何触发词时，视为"自包含查询"，改写纯属浪费 token 且有反作用。
     */
    boolean needsRewrite(String query) {
        if (query == null) return false;
        return CN_REFERENCE.matcher(query).find()
                || EN_REFERENCE.matcher(query).find()
                || CN_ORDINAL_REFERENCE.matcher(query).find()
                || EN_ORDINAL_REFERENCE.matcher(query).find();
    }

    /**
     * 粗略判断原查询和改写后查询的主语言是否被"翻译"了：
     *   - 原主体为中文（CJK 占比 ≥ 40%），改写后 CJK 占比 &lt; 10% -> flipped
     *   - 原主体为英文（ASCII 字母占比 ≥ 40%），改写后 ASCII 字母占比 &lt; 10% -> flipped
     */
    boolean languageFlipped(String original, String rewritten) {
        if (original == null || rewritten == null) return false;
        double oCjk = cjkRatio(original);
        double rCjk = cjkRatio(rewritten);
        double oAscii = asciiLetterRatio(original);
        double rAscii = asciiLetterRatio(rewritten);
        if (oCjk >= 0.4 && rCjk < 0.1) return true;
        if (oAscii >= 0.4 && rAscii < 0.1) return true;
        return false;
    }

    private static double cjkRatio(String s) {
        if (s == null || s.isEmpty()) return 0;
        int cjk = 0, total = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (Character.isWhitespace(c)) continue;
            total++;
            if (c >= 0x4E00 && c <= 0x9FFF) cjk++;
        }
        return total == 0 ? 0 : (double) cjk / total;
    }

    private static double asciiLetterRatio(String s) {
        if (s == null || s.isEmpty()) return 0;
        int ascii = 0, total = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (Character.isWhitespace(c)) continue;
            total++;
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) ascii++;
        }
        return total == 0 ? 0 : (double) ascii / total;
    }

    /* ---------------------------------------------------------------- */
    /*  响应清洗                                                        */
    /* ---------------------------------------------------------------- */

    /**
     * 清洗 LLM 返回内容：
     *   1. 剥离闭合的 &lt;think&gt;...&lt;/think&gt;；
     *   2. 若仍残留未闭合的 &lt;think&gt;，整段砍掉；
     *   3. 优先从 {"rewritten_query": "..."} 抽取（v2 prompt）；
     *   4. 去除 Markdown 代码围栏 / 外层引号 / 标签前缀；
     *   5. 取第一条非空且不以 Markdown 标题/列表符开头的文本行。
     *
     * 暴露 package-private 只为便于单元测试 —— 不要在业务代码直接调用。
     */
    String sanitize(String raw) {
        if (raw == null) return null;

        // 1. 去掉闭合的 <think>...</think>
        String s = THINK_TAG.matcher(raw).replaceAll("");
        // 2. 再兜底清理未闭合的 <think>
        s = THINK_OPEN.matcher(s).replaceAll("");

        // 3. 有 JSON 字段就优先用它
        Matcher m = JSON_REWRITE.matcher(s);
        if (m.find()) {
            return m.group(1).replace("\\\"", "\"").trim();
        }

        // 4. 去 Markdown 代码围栏 ```xxx ... ```
        s = s.replaceAll("(?m)^\\s*```\\w*\\s*", "")
             .replaceAll("```\\s*$", "")
             .trim();

        // 5. 去掉外层引号 / 书名号
        s = stripWrappingQuotes(s);

        // 6. 按行扫描，挑出第一条"像查询"的非空行
        for (String line : s.split("\\r?\\n")) {
            String l = line.trim();
            if (l.isEmpty()) continue;
            // 跳过 Markdown 标题、列表符、粗体星号（前导）
            l = l.replaceAll("^[#\\-\\*\\u2022\\s]+", "").trim();
            // 去掉 "改写后的查询：" 一类的标签前缀
            l = LABEL_PREFIX.matcher(l).replaceFirst("").trim();
            // 再清一次：label 后面可能还挂着 Markdown 收尾符（** / ` / 空格）
            l = l.replaceAll("^[\\*`\\s]+", "").replaceAll("[\\*`\\s]+$", "").trim();
            l = stripWrappingQuotes(l);
            if (!l.isEmpty()) {
                return l;
            }
        }
        return s;
    }

    private static String stripWrappingQuotes(String s) {
        if (s == null || s.length() < 2) return s;
        char a = s.charAt(0), z = s.charAt(s.length() - 1);
        if ((a == '"' && z == '"')
                || (a == '\u201C' && z == '\u201D')   // “”
                || (a == '\u300C' && z == '\u300D')   // 「」
                || (a == '\'' && z == '\'')) {
            return s.substring(1, s.length() - 1).trim();
        }
        return s;
    }

    private static String truncate(String s, int max) {
        if (s == null) return "";
        String flat = s.replaceAll("\\s+", " ");
        return flat.length() <= max ? flat : flat.substring(0, max) + "...(truncated)";
    }

    /* ---------------------------------------------------------------- */
    /*  提示词                                                          */
    /* ---------------------------------------------------------------- */

    private String buildPrompt(String query, ChatMemoryContext ctx) {
        if ("v1".equalsIgnoreCase(promptVersion)) {
            return buildPromptV1(query, ctx);
        }
        return buildPromptV2(query, ctx);
    }

    /** v1：原始纯文本约束（保留，便于对比） */
    private String buildPromptV1(String query, ChatMemoryContext ctx) {
        return "你是查询改写助手，服务于一个 RAG 检索系统。请根据对话历史，把用户「最新提问」改写为一个可以脱离上下文独立理解的检索查询。\n\n" +
                "改写要求：\n" +
                "1. 消除指代（它 / 这个 / 刚才提到的 / 上面的 等）。\n" +
                "2. 补全省略的主语、主题、对象。\n" +
                "3. 保留原提问的全部关键词、专业术语、约束条件。\n" +
                "4. 不要扩写新问题，不要改变用户意图。\n" +
                "5. 只输出改写后的查询本身，不要任何前缀、解释、引号、标点装饰。\n" +
                "6. 禁止输出 <think> 思维链、禁止换行、禁止 Markdown。\n\n" +
                "对话摘要：" + ctx.summaryOrPlaceholder() + "\n\n" +
                "近期对话：\n" + ctx.historyAsText() + "\n\n" +
                "用户最新提问：" + query + "\n\n" +
                "改写后的独立查询：";
    }

    /** v2：JSON 强约束 + 明确禁止回答与思维链（推荐用于推理型 MiniMax / DeepSeek-R1 / QwQ） */
    private String buildPromptV2(String query, ChatMemoryContext ctx) {
        return "你是 RAG 系统中的「查询改写器」。你的唯一职责是把用户最新提问改写成一个可以脱离上下文独立理解的检索查询。\n\n" +
                "硬性规则（务必遵守）：\n" +
                "A. 禁止思考过程：不要输出 <think>、<thinking>、分析、推理、换行说明。\n" +
                "B. 禁止回答用户问题：你的任务不是作答，只是把问题改成一个完整、独立的查询词。\n" +
                "C. 消除指代（它 / 这个 / 刚才提到的 / 上面的 等），并补全主题。\n" +
                "D. 保留原提问的全部关键词、专业术语、约束条件；不要扩写新问题、不改变用户意图。\n" +
                "E. 保持与原提问相同的语言：中文提问 -> 中文改写；English question -> English rewrite。\n" +
                "   绝对禁止跨语言翻译。\n" +
                "F. 只输出一行 JSON，结构固定为：{\"rewritten_query\": \"<改写后的查询>\"}。\n" +
                "   不要在 JSON 前后添加任何文字、代码围栏或 Markdown。\n\n" +
                "对话摘要：" + ctx.summaryOrPlaceholder() + "\n\n" +
                "近期对话：\n" + ctx.historyAsText() + "\n\n" +
                "用户最新提问：" + query + "\n\n" +
                "现在仅输出 JSON：";
    }
}
