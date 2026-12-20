import type { SourceOut } from '../lib/api';

export function SourceList({ sources }: { sources: SourceOut[] }) {
  if (!sources.length) return null;
  return (
    <details className="sources">
      <summary>参考资料（{sources.length}）</summary>
      <ol>
        {sources.map((source) => (
          <li key={source.chunk_id}>
            <div className="source-head">
              <span className="source-index">[{source.index}]</span>
              <span className="source-title">{source.document_title}</span>
              <span className="source-meta">
                分段 #{source.chunk_index + 1} · 相似度 {source.score.toFixed(3)}
              </span>
            </div>
            <p className="source-snippet">{source.content}</p>
          </li>
        ))}
      </ol>
    </details>
  );
}
