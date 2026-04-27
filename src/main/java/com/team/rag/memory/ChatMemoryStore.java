package com.team.rag.memory;

import java.util.List;

/**
 * 会话记忆存储抽象：上层屏蔽 in-memory / Redis 的差异
 */
public interface ChatMemoryStore {

    /** 读取该会话的所有对话轮（按时间顺序） */
    List<ChatTurn> loadTurns(Long memoryId);

    /** 读取该会话的已压缩摘要；不存在返回空串 */
    String loadSummary(Long memoryId);

    /** 追加一轮对话到末尾 */
    void appendTurn(Long memoryId, ChatTurn turn);

    /** 覆盖写摘要 */
    void saveSummary(Long memoryId, String summary);

    /** 只保留末尾 keepLast 轮，其余裁掉（用于摘要压缩后的清理） */
    void trimToLast(Long memoryId, int keepLast);

    /** 清空整个会话 */
    void clear(Long memoryId);
}
