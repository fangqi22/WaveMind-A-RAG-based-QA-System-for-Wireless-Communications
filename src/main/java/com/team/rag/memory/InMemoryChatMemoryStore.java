package com.team.rag.memory;

import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 进程内会话记忆存储：默认实现。
 * 仅在 rag.memory.backend=memory（或未配置）时激活。
 * 单机开发/演示用；生产需要横向扩展请切到 Redis。
 */
@Component
@ConditionalOnProperty(name = "rag.memory.backend", havingValue = "memory", matchIfMissing = true)
public class InMemoryChatMemoryStore implements ChatMemoryStore {

    private final ConcurrentHashMap<Long, List<ChatTurn>> turnsMap = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<Long, String> summaryMap = new ConcurrentHashMap<>();

    @Override
    public List<ChatTurn> loadTurns(Long memoryId) {
        List<ChatTurn> list = turnsMap.get(memoryId);
        if (list == null) return Collections.emptyList();
        synchronized (list) {
            return new ArrayList<>(list);
        }
    }

    @Override
    public String loadSummary(Long memoryId) {
        return summaryMap.getOrDefault(memoryId, "");
    }

    @Override
    public void appendTurn(Long memoryId, ChatTurn turn) {
        turnsMap.computeIfAbsent(memoryId, k -> Collections.synchronizedList(new ArrayList<>())).add(turn);
    }

    @Override
    public void saveSummary(Long memoryId, String summary) {
        if (summary == null) summary = "";
        summaryMap.put(memoryId, summary);
    }

    @Override
    public void trimToLast(Long memoryId, int keepLast) {
        List<ChatTurn> list = turnsMap.get(memoryId);
        if (list == null) return;
        synchronized (list) {
            if (list.size() <= keepLast) return;
            List<ChatTurn> tail = new ArrayList<>(list.subList(list.size() - keepLast, list.size()));
            list.clear();
            list.addAll(tail);
        }
    }

    @Override
    public void clear(Long memoryId) {
        turnsMap.remove(memoryId);
        summaryMap.remove(memoryId);
    }
}
