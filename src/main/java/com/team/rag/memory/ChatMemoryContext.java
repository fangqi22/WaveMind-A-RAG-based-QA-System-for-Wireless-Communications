package com.team.rag.memory;

import lombok.AllArgsConstructor;
import lombok.Data;

import java.util.Collections;
import java.util.List;
import java.util.stream.Collectors;

/**
 * 会话上下文快照：已压缩的历史摘要 + 最近 N 轮原始对话
 * 供查询重写 & 最终 prompt 构建使用
 */
@Data
@AllArgsConstructor
public class ChatMemoryContext {

    private final String summary;            // 可能为 null / ""
    private final List<ChatTurn> recentTurns; // 可能为空

    public static ChatMemoryContext empty() {
        return new ChatMemoryContext("", Collections.emptyList());
    }

    public boolean isEmpty() {
        return (summary == null || summary.isBlank()) && (recentTurns == null || recentTurns.isEmpty());
    }

    /**
     * 把 recentTurns 格式化为纯文本（用于喂给 LLM 的 prompt）
     */
    public String historyAsText() {
        if (recentTurns == null || recentTurns.isEmpty()) {
            return "(无)";
        }
        return recentTurns.stream()
                .map(t -> ("user".equals(t.getRole()) ? "用户" : "助手") + ": " + t.getContent())
                .collect(Collectors.joining("\n"));
    }

    public String summaryOrPlaceholder() {
        return (summary == null || summary.isBlank()) ? "(无)" : summary;
    }
}
