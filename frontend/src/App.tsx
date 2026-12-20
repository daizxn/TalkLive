import { useEffect, useState } from 'react';
import { api, type HealthInfo } from './lib/api';
import { useDigitalHuman } from './hooks/useDigitalHuman';
import { ChatPage } from './pages/ChatPage';
import { KnowledgeBasePage } from './pages/KnowledgeBasePage';
import { LogsPage } from './pages/LogsPage';

type PageKey = 'chat' | 'kb' | 'logs';

const PAGES: { key: PageKey; label: string; hint: string }[] = [
  { key: 'chat', label: '数字人问答', hint: 'RAG 问答与实时语音播报' },
  { key: 'kb', label: '知识库管理', hint: '文档导入、分段查看与检索测试' },
  { key: 'logs', label: '问答日志', hint: '历史问答与来源追溯' },
];

function readHash(): PageKey {
  const hash = window.location.hash.replace(/^#\/?/, '');
  return hash === 'kb' || hash === 'logs' ? hash : 'chat';
}

export default function App() {
  const [page, setPage] = useState<PageKey>(readHash);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [healthTick, setHealthTick] = useState(0);
  // 数字人连接提升到应用层：切换页面时 WebRTC 会话不会中断
  const digitalHuman = useDigitalHuman();

  useEffect(() => {
    const onHash = () => setPage(readHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const data = await api.health();
        if (!alive) return;
        setHealth(data);
        setHealthError(false);
      } catch {
        if (alive) setHealthError(true);
      }
    };
    void load();
    const timer = window.setInterval(load, 15000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [healthTick]);

  const navigate = (key: PageKey) => {
    window.location.hash = `#/${key}`;
    setPage(key);
    // 进入知识库或日志页时主动刷新一次后端状态
    if (key !== 'chat') setHealthTick((tick) => tick + 1);
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
            <span />
          </div>
          <div>
            <div className="brand-name">TalkLive</div>
            <div className="brand-sub">RAG 数字人文档咨询</div>
          </div>
        </div>

        <nav className="nav" aria-label="主导航">
          {PAGES.map((item) => (
            <button
              key={item.key}
              className={`nav-item ${page === item.key ? 'active' : ''}`}
              title={item.hint}
              onClick={() => navigate(item.key)}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div
          className="health"
          title={
            healthError
              ? '无法连接后端服务，请确认 uvicorn 已启动'
              : health
                ? `模型：${health.llm} · 向量：${health.embedding} · TTS：${health.tts} · 文档：${health.documents}`
                : '正在获取服务状态'
          }
        >
          <span className={`dot ${healthError ? 'bad' : health ? 'ok' : ''}`} />
          <span className="health-text">
            {healthError
              ? '后端离线'
              : health
                ? `${health.llm} · ${health.tts} · ${health.documents} 篇文档`
                : '连接中…'}
          </span>
        </div>
      </header>

      <main className="main">
        <section className={page === 'chat' ? 'page' : 'page hidden'}>
          <ChatPage digitalHuman={digitalHuman} />
        </section>
        <section className={page === 'kb' ? 'page' : 'page hidden'}>
          <KnowledgeBasePage />
        </section>
        <section className={page === 'logs' ? 'page' : 'page hidden'}>
          <LogsPage />
        </section>
      </main>

      <footer className="footer">
        TalkLive · 检索增强生成（RAG）+ 语音合成 + WebRTC 数字人 · 低成本文档咨询原型
      </footer>
    </div>
  );
}
