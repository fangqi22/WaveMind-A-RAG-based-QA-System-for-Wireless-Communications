package com.team.rag.memory;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Redis 会话记忆存储实现：
 *   turns    -> List<String>（每条是 JSON 序列化的 ChatTurn）
 *   summary  -> String
 *
 * 仅当 rag.memory.backend=redis 时激活。需要部署 Redis。
 * 使用 Spring Boot 自动装配的 StringRedisTemplate（Lettuce 客户端）。
 */
@Slf4j
@Component
@ConditionalOnProperty(name = "rag.memory.backend", havingValue = "redis")
public class RedisChatMemoryStore implements ChatMemoryStore {

    private final StringRedisTemplate redis;
    private final ObjectMapper objectMapper = new ObjectMapper();

    @Value("${rag.memory.redis-key-prefix:chat:memory:}")
    private String keyPrefix;

    public RedisChatMemoryStore(StringRedisTemplate redis) {
        this.redis = redis;
    }

    private String turnsKey(Long memoryId) {
        return keyPrefix + "turns:" + memoryId;
    }

    private String summaryKey(Long memoryId) {
        return keyPrefix + "summary:" + memoryId;
    }

    @Override
    public List<ChatTurn> loadTurns(Long memoryId) {
        List<String> raw = redis.opsForList().range(turnsKey(memoryId), 0, -1);
        if (raw == null || raw.isEmpty()) return Collections.emptyList();
        List<ChatTurn> result = new ArrayList<>(raw.size());
        for (String s : raw) {
            try {
                result.add(objectMapper.readValue(s, ChatTurn.class));
            } catch (JsonProcessingException e) {
                log.warn("反序列化 ChatTurn 失败，跳过：{}", s, e);
            }
        }
        return result;
    }

    @Override
    public String loadSummary(Long memoryId) {
        String s = redis.opsForValue().get(summaryKey(memoryId));
        return s == null ? "" : s;
    }

    @Override
    public void appendTurn(Long memoryId, ChatTurn turn) {
        try {
            redis.opsForList().rightPush(turnsKey(memoryId), objectMapper.writeValueAsString(turn));
        } catch (JsonProcessingException e) {
            log.error("序列化 ChatTurn 失败", e);
        }
    }

    @Override
    public void saveSummary(Long memoryId, String summary) {
        if (summary == null) summary = "";
        redis.opsForValue().set(summaryKey(memoryId), summary);
    }

    @Override
    public void trimToLast(Long memoryId, int keepLast) {
        // Redis LTRIM key -N -1 => 保留末尾 N 条
        redis.opsForList().trim(turnsKey(memoryId), -keepLast, -1);
    }

    @Override
    public void clear(Long memoryId) {
        redis.delete(turnsKey(memoryId));
        redis.delete(summaryKey(memoryId));
    }
}
