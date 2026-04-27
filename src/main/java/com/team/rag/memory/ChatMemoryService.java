package com.team.rag.memory;

import dev.langchain4j.model.chat.ChatLanguageModel;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

/**
 * 会话短期记忆服务：
 *  - 读取「已压缩摘要 + 最近 N 轮」作为上下文
 *  - 追加新一轮对话
 *  - 总轮数超过阈值时，调用 LLM 把最老的一批压缩进摘要，对新的一批保留原文（滑动窗口 + 摘要压缩）
 */
@Slf4j
@Service
public class ChatMemoryService {

    private final ChatMemoryStore store;
    private final ChatLanguageModel chatModel;

    @Value("${rag.memory.window-size:6}")
    private int windowSize;

    @Value("${rag.memory.summary-threshold:10}")
    private int summaryThreshold;

    public ChatMemoryService(ChatMemoryStore store, ChatLanguageModel chatModel) {
        this.store = store;
        this.chatModel = chatModel;
    }

    /**
     * 加载上下文：摘要 + 最近 windowSize 轮
     */
    public ChatMemoryContext loadContext(Long memoryId) {
        if (memoryId == null) return ChatMemoryContext.empty();
        String summary = store.loadSummary(memoryId);
        List<ChatTurn> turns = store.loadTurns(memoryId);
        if (turns.size() > windowSize) {
            turns = new ArrayList<>(turns.subList(turns.size() - windowSize, turns.size()));
        }
        return new ChatMemoryContext(summary, turns);
    }

    public void appendUser(Long memoryId, String content) {
        if (memoryId == null || content == null || content.isBlank()) return;
        store.appendTurn(memoryId, ChatTurn.user(content));
    }

    /**
     * 追加一条 assistant 回复，并在必要时触发压缩
     */
    public void appendAssistant(Long memoryId, String content) {
        if (memoryId == null || content == null || content.isBlank()) return;
        store.appendTurn(memoryId, ChatTurn.assistant(content));
        compressIfNeeded(memoryId);
    }

    private void compressIfNeeded(Long memoryId) {
        List<ChatTurn> turns = store.loadTurns(memoryId);
        if (turns.size() <= summaryThreshold) return;

        int compressCount = turns.size() - windowSize;
        if (compressCount <= 0) return;
        List<ChatTurn> toCompress = turns.subList(0, compressCount);

        String oldSummary = store.loadSummary(memoryId);
        String newSummary = summarize(oldSummary, toCompress);
        if (newSummary == null || newSummary.isBlank()) {
            // 压缩失败：放弃本次压缩，避免丢对话
            log.warn("会话[{}] 摘要压缩失败，保留原对话", memoryId);
            return;
        }
        store.saveSummary(memoryId, newSummary);
        store.trimToLast(memoryId, windowSize);
        log.info("会话[{}] 已压缩 {} 轮到摘要，保留最近 {} 轮", memoryId, compressCount, windowSize);
    }

    private String summarize(String oldSummary, List<ChatTurn> turns) {
        String history = turns.stream()
                .map(t -> ("user".equals(t.getRole()) ? "用户" : "助手") + ": " + t.getContent())
                .collect(Collectors.joining("\n"));

        String prompt = "你是对话摘要助手。请将「待压缩对话」浓缩为不超过 200 字的中文摘要，要求：\n" +
                "1. 保留用户意图、讨论的技术主题、已经给出的结论或关键信息。\n" +
                "2. 若存在「已有摘要」，把两者整合成一段连贯摘要，不要出现\"前文\"\"后文\"等元叙述。\n" +
                "3. 只输出摘要正文，不要加标题、解释、引号。\n\n" +
                "已有摘要：" + (oldSummary == null || oldSummary.isBlank() ? "(无)" : oldSummary) + "\n\n" +
                "待压缩对话：\n" + history + "\n\n" +
                "更新后的摘要：";

        try {
            String result = chatModel.generate(prompt);
            return result == null ? "" : result.trim();
        } catch (Exception e) {
            log.error("调用大模型生成摘要失败", e);
            return "";
        }
    }

    /** 手动清空会话（对外暴露接口备用） */
    public void clear(Long memoryId) {
        store.clear(memoryId);
    }
}
