package com.team.rag.config;

import dev.langchain4j.model.chat.ChatLanguageModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.model.chat.StreamingChatLanguageModel;
import dev.langchain4j.model.openai.OpenAiStreamingChatModel;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * RAG 核心配置：大模型、流式输出等（MiniMax 版本）
 */
@Configuration
public class RAGConfig {

    @Value("${langchain4j.openai.api-key}")
    private String apiKey;

    @Value("${langchain4j.openai.base-url}")
    private String baseUrl;

    @Value("${langchain4j.openai.chat-model.model-name}")
    private String chatModelName;

    @Value("${langchain4j.openai.chat-model.temperature}")
    private Double temperature;

    /**
     * 初始化流式大模型，用于最终答案生成，降低温度系数减少幻觉
     */
    @Bean
    public StreamingChatLanguageModel streamingChatModel() {
        return OpenAiStreamingChatModel.builder()
                .apiKey(apiKey)
                .baseUrl(baseUrl)
                .modelName(chatModelName)
                .temperature(temperature)
                .build();
    }

    /**
     * 非流式大模型：用于查询重写、对话摘要压缩等需要一次性拿到完整结果的短链路调用
     * 温度更低以提升确定性（重写/摘要类任务不希望有创造性发散）
     */
    @Bean
    public ChatLanguageModel chatModel() {
        return OpenAiChatModel.builder()
                .apiKey(apiKey)
                .baseUrl(baseUrl)
                .modelName(chatModelName)
                .temperature(0.0)
                .build();
    }
}
