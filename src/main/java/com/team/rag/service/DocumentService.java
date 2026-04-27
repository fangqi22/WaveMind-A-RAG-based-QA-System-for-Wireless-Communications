package com.team.rag.service;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.loader.FileSystemDocumentLoader;
import dev.langchain4j.data.document.parser.apache.pdfbox.ApachePdfBoxDocumentParser;
import dev.langchain4j.data.document.parser.apache.poi.ApachePoiDocumentParser;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.pinecone.PineconeEmbeddingStore;
import com.team.rag.bean.KnowledgeSegment;
import com.team.rag.mapper.KnowledgeSegmentMapper;
import com.team.rag.util.BM25Retriever;
import com.team.rag.util.SemanticSplitter;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.File;
import java.nio.file.Files;
import java.time.LocalDateTime;
import java.util.List;
import java.util.UUID;

/**
 * 文档服务：上传、解析、语义分块、向量化、入库。
 * 写入完成后主动失效 BM25 索引，让下一次检索重建。
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class DocumentService {

    private final SemanticSplitter semanticSplitter;
    private final EmbeddingModel embeddingModel;
    private final PineconeEmbeddingStore pineconeEmbeddingStore;
    private final KnowledgeSegmentMapper knowledgeSegmentMapper;
    private final BM25Retriever bm25Retriever;

    public String uploadAndStore(MultipartFile file, String docType) {
        try {
            if (file.isEmpty()) {
                return "文档文件不能为空";
            }
            String originalFilename = file.getOriginalFilename();
            if (originalFilename == null) {
                return "文档文件名无效";
            }

            log.info("开始处理文档：{}，类型：{}", originalFilename, docType);

            File tempFile = File.createTempFile(UUID.randomUUID().toString(),
                    originalFilename.substring(originalFilename.lastIndexOf(".")));
            file.transferTo(tempFile);

            Document document;
            if (originalFilename.endsWith(".pdf")) {
                document = FileSystemDocumentLoader.loadDocument(tempFile.getAbsolutePath(),
                        new ApachePdfBoxDocumentParser());
            } else if (originalFilename.endsWith(".doc") || originalFilename.endsWith(".docx")) {
                document = FileSystemDocumentLoader.loadDocument(tempFile.getAbsolutePath(),
                        new ApachePoiDocumentParser());
            } else {
                document = FileSystemDocumentLoader.loadDocument(tempFile.getAbsolutePath());
            }

            document.metadata().add("name", originalFilename);
            document.metadata().add("type", docType);
            document.metadata().add("size", file.getSize() + "B");

            // 语义分块
            List<TextSegment> semanticSegments = semanticSplitter.split(document);

            // 向量化并入库 Pinecone
            List<Embedding> embeddings = embeddingModel.embedAll(semanticSegments).content();
            pineconeEmbeddingStore.addAll(embeddings, semanticSegments);

            // 同步写入 MySQL（供 BM25 关键词检索使用）
            for (TextSegment segment : semanticSegments) {
                KnowledgeSegment ks = new KnowledgeSegment();
                ks.setDocName(originalFilename);
                ks.setDocType(docType);
                ks.setContent(segment.text());
                ks.setCreateTime(LocalDateTime.now());
                knowledgeSegmentMapper.insert(ks);
            }

            // 失效 BM25 索引，下次检索会读取最新分块
            bm25Retriever.invalidateIndex();

            Files.deleteIfExists(tempFile.toPath());

            log.info("文档[{}]处理完成，成功入库 {} 个语义块", originalFilename, semanticSegments.size());
            return String.format("文档[%s]上传并入库成功，生成 %d 个语义块",
                    originalFilename, semanticSegments.size());

        } catch (Exception e) {
            log.error("文档处理失败", e);
            return "文档处理失败：" + e.getMessage();
        }
    }
}
