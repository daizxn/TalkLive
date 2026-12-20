import { useCallback, useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { api, type QALog } from '../lib/api';
import { formatTime, truncate } from '../lib/format';
import { Modal } from '../components/Modal';
import { SourceList } from '../components/SourceList';

const PAGE_SIZE = 10;

export function LogsPage() {
  const [items, setItems] = useState<QALog[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [keyword, setKeyword] = useState('');
  const [applied, setApplied] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selected, setSelected] = useState<QALog | null>(null);

  const load = useCallback(async (p: number, q: string) => {
    setLoading(true);
    try {
      const data = await api.listLogs(p, PAGE_SIZE, q);
      setItems(data.items);
      setTotal(data.total);
      setError('');
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载问答日志失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load(page, applied);
  }, [load, page, applied]);

  const onSearch = (event: FormEvent) => {
    event.preventDefault();
    setPage(1);
    setApplied(keyword.trim());
  };

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  const handleDelete = async (log: QALog) => {
    if (!window.confirm(`确认删除日志 #${log.id}？`)) return;
    try {
      await api.deleteLog(log.id);
      if (selected?.id === log.id) setSelected(null);
      if (items.length === 1 && page > 1) {
        setPage(page - 1);
      } else {
        await load(page, applied);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '删除失败');
    }
  };

  return (
    <div className="page-stack">
      <section className="card section-pad">
        <div className="section-title">
          <div>
            <h2>问答日志</h2>
            <p>记录每次问答的问题、回答、召回来源与耗时，便于效果分析与问题追溯</p>
          </div>
          <span className="pill-note">共 {total} 条</span>
        </div>

        <form className="search-row" onSubmit={onSearch}>
          <input
            className="input"
            value={keyword}
            onChange={(event) => setKeyword(event.target.value)}
            placeholder="按问题或回答关键词搜索"
          />
          <button className="btn primary" type="submit" disabled={loading}>
            搜索
          </button>
        </form>

        {error && <div className="alert-inline">{error}</div>}

        {loading ? (
          <div className="empty-state">正在加载日志…</div>
        ) : items.length === 0 ? (
          <div className="empty-state">
            <strong>暂无问答日志</strong>
            在「数字人问答」中提出第一个问题后，这里会自动记录。
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>时间</th>
                  <th>问题</th>
                  <th>回答摘要</th>
                  <th>来源</th>
                  <th>耗时</th>
                  <th>模型</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {items.map((log) => (
                  <tr key={log.id} className="clickable" onClick={() => setSelected(log)}>
                    <td className="nowrap">{formatTime(log.created_at)}</td>
                    <td className="cell-question">{truncate(log.question, 36)}</td>
                    <td>
                      {log.error ? (
                        <span className="err-text">{truncate(log.error, 36)}</span>
                      ) : (
                        truncate(log.answer, 40)
                      )}
                    </td>
                    <td>{log.retrieved_count}</td>
                    <td className="nowrap">{log.latency_ms} ms</td>
                    <td className="nowrap">{log.model}</td>
                    <td onClick={(event) => event.stopPropagation()}>
                      <div className="actions">
                        <button className="btn ghost small" onClick={() => setSelected(log)}>
                          详情
                        </button>
                        <button className="btn danger small" onClick={() => void handleDelete(log)}>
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

        <div className="pagination">
          <span>
            第 {page} / {totalPages} 页 · 共 {total} 条
          </span>
          <div className="pager">
            <button
              className="btn ghost small"
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1 || loading}
            >
              上一页
            </button>
            <button
              className="btn ghost small"
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page >= totalPages || loading}
            >
              下一页
            </button>
          </div>
        </div>
      </section>

      {selected && (
        <Modal title={`问答日志 #${selected.id}`} onClose={() => setSelected(null)}>
          <div className="meta-grid">
            <div>
              <span>时间</span>
              <strong>{formatTime(selected.created_at)}</strong>
            </div>
            <div>
              <span>模型</span>
              <strong>{selected.model}</strong>
            </div>
            <div>
              <span>耗时</span>
              <strong>{selected.latency_ms} ms</strong>
            </div>
            <div>
              <span>召回片段</span>
              <strong>{selected.retrieved_count} 条</strong>
            </div>
            <div>
              <span>会话 ID</span>
              <strong>{selected.session_id ?? '—'}</strong>
            </div>
            <div>
              <span>状态</span>
              <strong>{selected.error ? '生成失败' : '正常'}</strong>
            </div>
          </div>

          <div className="detail-block">
            <h4>用户问题</h4>
            <p>{selected.question}</p>
          </div>
          <div className="detail-block">
            <h4>回答</h4>
            {selected.error && <div className="alert-inline">{selected.error}</div>}
            <p>{selected.answer || '（无回答内容）'}</p>
          </div>
          {selected.sources.length > 0 && (
            <div className="detail-block">
              <h4>召回来源</h4>
              <SourceList sources={selected.sources} />
            </div>
          )}
        </Modal>
      )}
    </div>
  );
}
