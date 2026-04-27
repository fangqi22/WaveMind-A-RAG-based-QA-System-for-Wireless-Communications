package com.team.rag.bean;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 知识库文本分块实体，对应 knowledge_segment 表
 * 用于 BM25 关键词检索，存储文档分块的原始文本
 */
@Data
@TableName("knowledge_segment")
public class KnowledgeSegment {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 文档名称 */
    private String docName;

    /** 文档类型 */
    private String docType;

    /** 分块文本内容 */
    private String content;

    private LocalDateTime createTime;
}
