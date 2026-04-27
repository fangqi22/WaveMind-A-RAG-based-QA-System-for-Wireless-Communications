package com.team.rag.util;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * 聚焦 QueryRewriter 的响应清洗逻辑（不依赖 Spring / LLM）。
 *
 * 这些用例覆盖实际线上碰到的几种坑：
 *   1. MiniMax / DeepSeek-R1 / QwQ 在查询改写里把 &lt;think&gt; 思维链一起吐出来；
 *   2. 模型把"改写"当成"作答"，返回一整篇 Markdown；
 *   3. v2 prompt 要求的 JSON 输出；
 *   4. 未闭合 &lt;think&gt;（截断 / token 提前结束）；
 *   5. 外层引号、"改写后的查询:" 前缀等各种装饰。
 */
class QueryRewriterSanitizeTest {

    private final QueryRewriter rw = new QueryRewriter(null); // sanitize 不依赖 chatModel

    @Test
    void stripsThinkBlockAndReturnsFirstLine() {
        String raw = "<think>用户上文问了 OFDM，这里\"它\"指 OFDM 符号...</think>\n" +
                "OFDM 符号和循环前缀（CP）是什么关系";
        assertEquals("OFDM 符号和循环前缀（CP）是什么关系", rw.sanitize(raw));
    }

    @Test
    void stripsThinkingVariant() {
        String raw = "<thinking>reasoning here</thinking>OFDM 符号结构是什么";
        assertEquals("OFDM 符号结构是什么", rw.sanitize(raw));
    }

    @Test
    void handlesUnterminatedThinkTag() {
        // 模型 token 提前截断，</think> 没来得及吐
        String raw = "<think>正在分析...";
        assertTrue(rw.sanitize(raw) == null || rw.sanitize(raw).isEmpty());
    }

    @Test
    void extractsJsonRewrittenQuery() {
        String raw = "{\"rewritten_query\": \"OFDM 符号与循环前缀 CP 的关系\"}";
        assertEquals("OFDM 符号与循环前缀 CP 的关系", rw.sanitize(raw));
    }

    @Test
    void extractsJsonEvenWithThinkAround() {
        String raw = "<think>先想一想</think>\n" +
                "```json\n{\"rewritten_query\":\"LTE 中 CP 的长度如何选择\"}\n```";
        assertEquals("LTE 中 CP 的长度如何选择", rw.sanitize(raw));
    }

    @Test
    void stripsMarkdownBoldAndLabelPrefix() {
        String raw = "**改写后的查询：** OFDM 符号与循环前缀的关系";
        assertEquals("OFDM 符号与循环前缀的关系", rw.sanitize(raw));
    }

    @Test
    void stripsWrappingQuotes() {
        assertEquals("循环前缀的作用", rw.sanitize("\"循环前缀的作用\""));
        assertEquals("循环前缀的作用", rw.sanitize("\u201C循环前缀的作用\u201D"));
        assertEquals("循环前缀的作用", rw.sanitize("「循环前缀的作用」"));
    }

    @Test
    void takesFirstLineWhenModelWritesEssay() {
        // 典型翻车：模型把"改写"理解成"作答"，返回一整篇 Markdown
        String raw = "OFDM 符号与循环前缀（CP）的关系\n" +
                "\n" +
                "1. CP 是 OFDM 符号的一部分\n" +
                "   - 每个 OFDM 符号在时域上会在头部插入一段复制自尾部的波形...\n" +
                "2. 作用与意义\n" +
                "   - 保护间隔 GI、保持子载波正交性、简化信道估计。\n";
        // 不论取第一行还是截断，不应该把整篇返回出去
        String out = rw.sanitize(raw);
        assertNotNull(out);
        assertTrue(out.length() < 100, "清洗后应只保留第一行，当前=" + out);
        assertTrue(out.contains("OFDM"));
        assertTrue(out.contains("循环前缀") || out.contains("CP"));
    }

    @Test
    void returnsNullOnNullInput() {
        assertNull(rw.sanitize(null));
    }

    /* ---------------- needsRewrite / languageFlipped ---------------- */

    @Test
    void skipRewriteWhenQueryIsSelfContained_Chinese() {
        // 自包含的中文问题，不应走 LLM 改写
        assertFalse(rw.needsRewrite("循环前缀是什么"));
        assertFalse(rw.needsRewrite("OFDM 的定义和作用"));
    }

    @Test
    void skipRewriteWhenQueryIsSelfContained_English() {
        assertFalse(rw.needsRewrite("what is cyclic prefix"));
        assertFalse(rw.needsRewrite("OFDM symbol structure"));
    }

    @Test
    void rewriteWhenQueryHasPronouns_Chinese() {
        assertTrue(rw.needsRewrite("它和循环前缀是什么关系"));
        assertTrue(rw.needsRewrite("这个和上面的有什么区别"));
        assertTrue(rw.needsRewrite("刚才提到的那个参数"));
    }

    @Test
    void rewriteWhenQueryHasPronouns_English() {
        assertTrue(rw.needsRewrite("what is it used for"));
        assertTrue(rw.needsRewrite("how does this differ from the above"));
    }

    @Test
    void flaggsLanguageFlipChineseToEnglish() {
        assertTrue(rw.languageFlipped("循环前缀是什么", "definition of cyclic prefix"));
    }

    @Test
    void flaggsLanguageFlipEnglishToChinese() {
        // 这次线上踩的坑
        assertTrue(rw.languageFlipped("what is cyclic prefix", "循环前缀的定义"));
    }

    @Test
    void doesNotFlagSameLanguageRewrite() {
        assertFalse(rw.languageFlipped(
                "它和循环前缀是什么关系",
                "OFDM 符号和循环前缀的关系"));
        assertFalse(rw.languageFlipped(
                "what is it used for",
                "what is cyclic prefix used for"));
    }
}
