package com.team.rag.config;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.output.Response;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.*;
import org.springframework.web.client.RestTemplate;

import java.util.*;

/**
 * MiniMax 自定义 EmbeddingModel：直接调用 REST API，避免 openai4j 解析兼容性问题
 */
@Slf4j
public class MiniMaxEmbeddingModel implements EmbeddingModel {

    private final String apiKey;
    private final String baseUrl;
    private final String modelName;
    private final RestTemplate restTemplate = new RestTemplate();

    public MiniMaxEmbeddingModel(String apiKey, String baseUrl, String modelName) {
        this.apiKey = apiKey;
        this.baseUrl = baseUrl;
        this.modelName = modelName;
    }

    @Override
    public Response<List<Embedding>> embedAll(List<TextSegment> textSegments) {
        List<String> texts = textSegments.stream().map(TextSegment::text).toList();

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        headers.setBearerAuth(apiKey);

        Map<String, Object> requestBody = new HashMap<>();
        requestBody.put("model", modelName);
        requestBody.put("texts", texts);
        requestBody.put("type", "db");  // MiniMax 要求传入 type 字段：db=存储用，query=查询用

        HttpEntity<Map<String, Object>> request = new HttpEntity<>(requestBody, headers);

        try {
            ResponseEntity<Map> response = restTemplate.postForEntity(
                    baseUrl + "/embeddings", request, Map.class);

            Map<String, Object> body = response.getBody();
            log.debug("MiniMax embedding raw response: {}", body);

            // 标准 OpenAI 格式：data[].embedding
            if (body != null && body.containsKey("data")) {
                return parseDataFormat(body);
            }
            // MiniMax 自有格式：vectors[]
            if (body != null && body.containsKey("vectors")) {
                return parseVectorsFormat(body);
            }

            log.error("MiniMax embedding 未知响应格式: {}", body);
            throw new RuntimeException("MiniMax embedding 响应格式不支持，完整响应: " + body);

        } catch (Exception e) {
            log.error("MiniMax embedding API 调用失败", e);
            throw new RuntimeException("Embedding 调用失败: " + e.getMessage(), e);
        }
    }

    @SuppressWarnings("unchecked")
    private Response<List<Embedding>> parseDataFormat(Map<String, Object> body) {
        List<Map<String, Object>> data = (List<Map<String, Object>>) body.get("data");
        List<Embedding> embeddings = new ArrayList<>();
        for (Map<String, Object> item : data) {
            List<Double> embeddingList = (List<Double>) item.get("embedding");
            embeddings.add(Embedding.from(toFloatArray(embeddingList)));
        }
        return Response.from(embeddings);
    }

    @SuppressWarnings("unchecked")
    private Response<List<Embedding>> parseVectorsFormat(Map<String, Object> body) {
        List<Map<String, Object>> vectors = (List<Map<String, Object>>) body.get("vectors");
        List<Embedding> embeddings = new ArrayList<>();
        for (Map<String, Object> item : vectors) {
            List<Double> embeddingList = (List<Double>) item.get("embedding");
            embeddings.add(Embedding.from(toFloatArray(embeddingList)));
        }
        return Response.from(embeddings);
    }

    private float[] toFloatArray(List<Double> list) {
        float[] arr = new float[list.size()];
        for (int i = 0; i < list.size(); i++) {
            arr[i] = list.get(i).floatValue();
        }
        return arr;
    }
}
