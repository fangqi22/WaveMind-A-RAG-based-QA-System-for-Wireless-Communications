package com.team.rag.memory;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

/**
 * 单轮对话实体：role = "user" | "assistant"
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
public class ChatTurn {

    private String role;
    private String content;
    private long timestamp;

    @JsonCreator
    public static ChatTurn of(@JsonProperty("role") String role,
                              @JsonProperty("content") String content,
                              @JsonProperty("timestamp") long timestamp) {
        return new ChatTurn(role, content, timestamp);
    }

    public static ChatTurn user(String content) {
        return new ChatTurn("user", content, System.currentTimeMillis());
    }

    public static ChatTurn assistant(String content) {
        return new ChatTurn("assistant", content, System.currentTimeMillis());
    }
}
