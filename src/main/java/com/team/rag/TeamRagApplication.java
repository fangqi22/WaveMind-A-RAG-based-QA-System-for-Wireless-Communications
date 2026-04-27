package com.team.rag;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.mybatis.spring.annotation.MapperScan;

/**
 * 团队 RAG 知识库项目启动类
 */
@SpringBootApplication
@MapperScan("com.team.rag.mapper")
public class TeamRagApplication {
    public static void main(String[] args) {
        SpringApplication.run(TeamRagApplication.class, args);
    }
}
