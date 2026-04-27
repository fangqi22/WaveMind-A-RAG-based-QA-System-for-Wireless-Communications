CREATE DATABASE IF NOT EXISTS team_rag DEFAULT CHARACTER SET utf8mb4;

USE team_rag;

CREATE TABLE IF NOT EXISTS knowledge_segment (
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    doc_name    VARCHAR(255)  NOT NULL COMMENT '文档名称',
    doc_type    VARCHAR(64)   NOT NULL COMMENT '文档类型',
    content     LONGTEXT      NOT NULL COMMENT '分块文本内容',
    create_time DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='知识库文本分块表（用于BM25检索）';
