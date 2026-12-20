import { useCallback, useEffect, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent, FormEvent } from 'react';
import { api, type DocumentDetail, type DocumentInfo, type SearchHit } from '../lib/api';
import { formatBytes, formatTime, truncate } from '../lib/format';
import { Modal } from '../components/Modal';

const ACCEPT = '.txt,.md,.markdown,.pdf,.docx';

function StatusBadge({ status }: { status: string }) {
  if (status === 'ready') return <span className="badge ok">已入库</span>;
  if (status === 'failed') return <span className="badge fail">处理失败</span>;
  return <span className="badge pending">处理中</span>;
}

export function KnowledgeBasePage() {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [dragging, setDragging] = useState(false);
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [busyId, setBusyId] = useState<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [searchQuery, setSearchQuery] = useState('');
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState('');
  const [searchHits, setSearchHits] = useState<SearchHit[] | null>(null);

  const refresh = useCallback(async () => {
    try {
      setDocs(await api.listDocuments());
      setError('');
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载文档列表失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleFiles = async (files: FileList | File[]) => {
    const list = Array.from(files);
    if (!list.length) return;
    setError('');
    setNotice('');
    let ok = 0;
    const failures: string[] = [];
    for (let i = 0; i < list.length; i += 1) {
      const file = list[i];
      setUploading(`正在上传并建立索引 ${i + 1}/${list.length}：${file.name}`);
      try {
        await api.uploadDocument(file);
        ok += 1;
      } catch (err) {
        failures.push(`${file.name}：${err instanceof Error ? err.message : '上传失败'}`);
      }
    }
    setUploading('');
    await refresh();
    if (ok > 0) setNotice(`成功入库 ${ok} 篇文档，已完成切分、向量化与索引构建。`);
    if (failures.length > 0) setError(failures.join('；'));
  };

  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (event.target.files) void handleFiles(event.target.files);
    event.target.value = '';
  };

  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setDragging(false);
    if (event.dataTransfer.files.length > 0) void handleFiles(event.dataTransfer.files);
  };

  const openDetail = async (doc: DocumentInfo) => {
    try {
      setDetail(await api.getDocument(doc.id));
    } catch (err) {
      setError(err instanceof Error ? err.message : '获取文档详情失败');
    }
  };

  const handleReindex = async (doc: DocumentInfo) => {
    setBusyId(doc.id);
    setError('');
    setNotice('');
    try {
      const updated = await api.reindexDocument(doc.id);
      setNotice(`《${doc.title}》重建索引完成，共 ${updated.chunk_count} 个分段。`);
      if (detail?.id === doc.id) setDetail(updated);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : '重建索引失败');
      await refresh();
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (doc: DocumentInfo) => {
    if (!window.confirm(`确认删除《${doc.title}》及其全部分段索引？`)) return;
    setBusyId(doc.id);
    setError('');
    setNotice('');
    try {
      await api.deleteDocument(doc.id);
      if (detail?.id === doc.id) setDetail(null);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : '删除失败');
    } finally {
      setBusyId(null);
    }
  };

  const onSearch = async (event: FormEvent) => {
    event.preventDefault();
    const query = searchQuery.trim();
    if (!query) return;
    setSearching(true);
    setSearchError('');
    try {
      const res = await api.search(query);
      setSearchHits(res.hits);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : '检索失败');
      setSearchHits([]);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="page-stack">
      {/* ---- 上传区 ---- */}
      <section className="card section-pad">
        <div className="section-title">
          <div>
            <h2>导入私有文档</h2>
            <p>支持 TXT / Markdown / PDF / DOCX，上传后自动完成文本抽取、切分、向量化与入库</p>
          </div>
          <span className="pill-note">当前 {docs.length} 篇文档</span>
        </div>

        <label
          className={`dropzone ${dragging ? 'dragging' : ''}`}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPT}
            multiple
            onChange={onFileChange}
            disabled={Boolean(uploading)}
          />
          {uploading ? (
            <div className="dropzone-uploading">
              <span className="spinner" />
              <span>{uploading}</span>
            </div>
          ) : (
            <>
              <div className="dropzone-icon" aria-hidden="true">
                ↑
              </div>
              <div className="dropzone-title">点击选择文件，或将文档拖拽到此处</div>
              <div className="dropzone-hint">单个文件不超过 20 MB · 支持批量上传 · 相同内容自动去重</div>
            </>
          )}
        </label>

        {notice && <div className="alert-inline success">{notice}</div>}
        {error && <div className="alert-inline">{error}</div>}
      </section>

      {/* ---- 文档列表 ---- */}
      <section className="card section-pad">
        <div className="section-title">
          <div>
            <h2>知识库文档</h2>
            <p>查看分段内容、重建索引或删除文档</p>
          </div>
          <button className="btn ghost small" onClick={() => void refresh()} disabled={loading}>
            {loading ? '刷新中…' : '刷新列表'}
          </button>
        </div>

        {loading ? (
          <div className="empty-state">正在加载文档列表…</div>
        ) : docs.length === 0 ? (
          <div className="empty-state">
            <strong>知识库还是空的</strong>
            请先上传文档，然后在「数字人问答」中提问验证效果。
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>文档</th>
                  <th>状态</th>
                  <th>分段数</th>
                  <th>大小</th>
                  <th>上传时间</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {docs.map((doc) => (
                  <tr key={doc.id}>
                    <td>
                      <div className="cell-title">{doc.title}</div>
                      <div className="cell-sub">{doc.filename}</div>
                    </td>
                    <td>
                      <StatusBadge status={doc.status} />
                      {doc.error && <div className="cell-sub err-text">{truncate(doc.error, 60)}</div>}
                    </td>
                    <td>{doc.chunk_count}</td>
                    <td>{formatBytes(doc.size_bytes)}</td>
                    <td className="nowrap">{formatTime(doc.created_at)}</td>
                    <td>
                      <div className="actions">
                        <button className="btn ghost small" onClick={() => void openDetail(doc)}>
                          查看分段
                        </button>
                        <button
                          className="btn ghost small"
                          onClick={() => void handleReindex(doc)}
                          disabled={busyId === doc.id}
                        >
                          {busyId === doc.id ? '处理中…' : '重建索引'}
                        </button>
                        <button
                          className="btn danger small"
                          onClick={() => void handleDelete(doc)}
                          disabled={busyId === doc.id}
                        >
                          删除
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* ---- 检索测试 ---- */}
      <section className="card section-pad">
        <div className="section-title">
          <div>
            <h2>检索测试</h2>
            <p>输入问题，查看向量相似度召回的文档片段，用于调优切分与检索参数</p>
          </div>
        </div>
        <form className="search-row" onSubmit={onSearch}>
          <input
            className="input"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="例如：退款需要多久到账？"
          />
          <button className="btn primary" type="submit" disabled={searching || !searchQuery.trim()}>
            {searching ? '检索中…' : '检索'}
          </button>
        </form>

        {searchError && <div className="alert-inline">{searchError}</div>}

        {searchHits !== null && (
          <div className="hit-list">
            {searchHits.length === 0 ? (
              <div className="empty-state">未检索到相关片段。请确认文档已入库，或换一种问法。</div>
            ) : (
              searchHits.map((hit) => (
                <div key={hit.chunk_id} className="hit">
                  <div className="hit-head">
                    <span className="source-index">#{hit.chunk_index + 1}</span>
                    <span className="source-title">{hit.document_title}</span>
                    <span className="source-meta">相似度 {hit.score.toFixed(4)}</span>
                    <span className="score-bar" aria-hidden="true">
                      <span style={{ width: `${Math.max(4, Math.min(100, hit.score * 100))}%` }} />
                    </span>
                  </div>
                  <p className="hit-content">{hit.content}</p>
                </div>
              ))
            )}
          </div>
        )}
      </section>

      {detail && (
        <Modal title={`《${detail.title}》分段（${detail.chunks.length}）`} onClose={() => setDetail(null)}>
          {detail.chunks.length === 0 ? (
            <div className="empty-state">该文档暂无分段</div>
          ) : (
            detail.chunks.map((chunk) => (
              <div key={chunk.id} className="chunk-item">
                <div className="chunk-head">
                  <span>分段 #{chunk.chunk_index + 1}</span>
                  <span>{chunk.char_count} 字</span>
                </div>
                <div className="chunk-text">{chunk.content}</div>
              </div>
            ))
          )}
        </Modal>
      )}
    </div>
  );
}
