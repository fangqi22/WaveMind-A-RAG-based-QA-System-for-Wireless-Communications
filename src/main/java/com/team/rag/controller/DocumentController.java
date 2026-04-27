package com.team.rag.controller;

import com.team.rag.service.DocumentService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 文档管理接口：上传、批量上传
 */
@Slf4j
@Tag(name = "文档管理", description = "团队 RAG 知识库文档上传接口")
@RestController
@RequestMapping("/api/document")
@RequiredArgsConstructor
public class DocumentController {

    private final DocumentService documentService;

    /**
     * 单文件上传（保留原接口用于前端串行循环调用 / 兼容旧客户端）
     */
    @Operation(summary = "文档上传并入库向量库")
    @PostMapping(value = "/upload", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public String upload(
            @RequestPart("file") MultipartFile file,
            @RequestParam("docType") String docType) {
        return documentService.uploadAndStore(file, docType);
    }

    /**
     * 批量上传：一次传多个文件。
     *
     * <p>后端**串行**处理每个文件（一次 10-20 个并行会把 embedding 和 Pinecone 打爆），
     * 单个文件失败不会影响其他文件，返回一份按文件名索引的结果数组，前端可以逐条展示。
     *
     * <p>调用方式（curl）：
     * <pre>
     * curl -X POST http://localhost:8080/api/document/upload-batch \
     *      -F "files=@a.pdf" -F "files=@b.pdf" -F "docType=技术文档"
     * </pre>
     */
    @Operation(summary = "批量文档上传并入库向量库")
    @PostMapping(value = "/upload-batch", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public Map<String, Object> uploadBatch(
            @RequestPart("files") List<MultipartFile> files,
            @RequestParam("docType") String docType) {

        log.info("收到批量上传请求：{} 个文件，docType={}", files == null ? 0 : files.size(), docType);

        List<Map<String, Object>> results = new ArrayList<>();
        int ok = 0, fail = 0;

        if (files != null) {
            for (MultipartFile f : files) {
                Map<String, Object> item = new LinkedHashMap<>();
                String name = f.getOriginalFilename();
                item.put("name", name);
                try {
                    String msg = documentService.uploadAndStore(f, docType);
                    // DocumentService 出错时返回以 "文档处理失败" 开头的字符串，不抛异常
                    boolean success = msg != null && !msg.startsWith("文档处理失败")
                            && !msg.startsWith("文档文件");
                    item.put("success", success);
                    item.put("message", msg);
                    if (success) ok++; else fail++;
                } catch (Exception e) {
                    log.error("批量上传处理文件 [{}] 时抛异常", name, e);
                    item.put("success", false);
                    item.put("message", "处理异常：" + e.getMessage());
                    fail++;
                }
                results.add(item);
            }
        }

        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("total", results.size());
        resp.put("success", ok);
        resp.put("failed", fail);
        resp.put("results", results);
        log.info("批量上传完成：total={}, ok={}, fail={}", results.size(), ok, fail);
        return resp;
    }
}
