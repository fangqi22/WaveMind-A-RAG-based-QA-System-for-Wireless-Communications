package com.team.rag.bean;

import lombok.AllArgsConstructor;
import lombok.Data;

import java.util.List;

/**
 * RAG 评测接口响应体：完整答案 + 检索到的 context 列表
 */
@Data
@AllArgsConstructor
public class EvalResultResponse {
    /** 大模型生成的完整答案 */
    private String answer;
    /** RRF 融合后送入 prompt 的 chunk 文本列表（供 RAGAS 计算 context 指标） */
    private List<String> contexts;
}
