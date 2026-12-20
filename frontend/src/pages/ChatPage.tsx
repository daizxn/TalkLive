import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { api, type SourceOut } from '../lib/api';
import type { DigitalHumanController } from '../hooks/useDigitalHuman';
import { SourceList } from '../components/SourceList';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: SourceOut[];
  logId?: number;
  turnId?: string;
  latencyMs?: number;
  model?: string;
  error?: boolean;
}

const SUGGESTED_QUESTIONS = [
  '标准版退款需要多久到账？',
  '人工客服的服务时间是几点到几点？',
  '私有化部署需要什么服务器配置？',
];

function newId(): string {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export function ChatPage({ digitalHuman }: { digitalHuman: DigitalHumanController }) {
  const {
    sessionId,
    connection,
    playback,
    subtitle,
    speakingTurn,
    durationMs,
    lastError,
    connect,
    attachVideo,
    speak,
    interrupt,
  } = digitalHuman;

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const [muted, setMuted] = useState(false);

  useEffect(() => {
    const el = videoRef.current;
    if (el) attachVideo(el);
  }, [attachVideo]);

  useEffect(() => {
    const el = videoRef.current;
    if (el) el.muted = muted;
  }, [muted, connection]);

  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
  }, [messages, loading]);

  const handleConnect = () => {
    const el = videoRef.current;
    if (el) void connect(el);
  };

  const submitQuestion = async (raw: string) => {
    const question = raw.trim();
    if (!question || loading) return;
    if (playback !== 'idle') interrupt();

    setInput('');
    setMessages((prev) => [...prev, { id: newId(), role: 'user', content: question }]);
    setLoading(true);
    try {
      const res = await api.ask(question, sessionId);
      const turnId = `turn-${res.log_id}`;
      setMessages((prev) => [
        ...prev,
        {
          id: newId(),
          role: 'assistant',
          content: res.answer,
          sources: res.sources,
          logId: res.log_id,
          turnId,
          latencyMs: res.latency_ms,
          model: res.model,
        },
      ]);
      if (autoSpeak && connection === 'connected') {
        speak(turnId, res.answer, res.log_id);
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: newId(),
          role: 'assistant',
          content: err instanceof Error ? err.message : '问答请求失败',
          error: true,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    void submitQuestion(input);
  };

  const statusTone =
    connection !== 'connected'
      ? 'off'
      : playback === 'speaking'
        ? 'live'
        : playback === 'preparing'
          ? 'warn'
          : 'idle';

  const statusText =
    connection === 'connected'
      ? playback === 'speaking'
        ? `播报中${durationMs > 0 ? ` · ${(durationMs / 1000).toFixed(1)}s` : ''}`
        : playback === 'preparing'
          ? '语音合成中…'
          : '待机中'
      : connection === 'connecting'
        ? '连接中…'
        : connection === 'failed'
          ? '连接失败'
          : '未连接';

  return (
    <div className="chat-layout">
      {/* ------------- 数字人舞台 ------------- */}
      <section className="card stage-card">
        <div className="stage">
          <video
            ref={videoRef}
            className={`stage-video ${connection === 'connected' ? 'visible' : ''}`}
            autoPlay
            playsInline
            muted={muted}
          />

          {connection !== 'connected' && (
            <div className="stage-empty">
              <div className="stage-empty-orb">
                <span className="orb-eye" />
                <span className="orb-eye" />
                <span className="orb-mouth" />
              </div>
              <h2>连接数字人讲解员</h2>
              <p>通过 WebRTC 接收低延迟音视频流，连接后即可实时口型播报回答。</p>
              {connection === 'connecting' ? (
                <div className="spinner" aria-label="连接中" />
              ) : (
                <button className="btn primary" onClick={handleConnect}>
                  连接数字人
                </button>
              )}
            </div>
          )}

          <div className="stage-top">
            <div className="stage-brand">
              <span className={`live-dot ${connection === 'connected' ? 'on' : ''}`} />
              TalkLive 数字人
            </div>
            <div className={`status-pill ${statusTone}`}>
              <span className="dot" />
              {statusText}
            </div>
          </div>

          {subtitle && (
            <div className="subtitle-bar" role="status" aria-live="polite">
              <span>{subtitle}</span>
            </div>
          )}

          {connection === 'connected' && (
            <div className="stage-controls">
              <button className="btn ghost" onClick={interrupt} disabled={playback === 'idle'}>
                ■ 打断播报
              </button>
              <button className="btn ghost" onClick={() => setMuted((m) => !m)}>
                {muted ? '取消静音' : '静音'}
              </button>
              <button className="btn ghost" onClick={handleConnect}>
                重连
              </button>
            </div>
          )}
        </div>

        {lastError && <div className="alert-inline">{lastError}</div>}

        <div className="stage-meta">
          <span>会话 {sessionId}</span>
          <span>音频 48kHz · 视频 25fps · 口型由语音驱动</span>
        </div>
      </section>

      {/* ------------- 问答面板 ------------- */}
      <section className="card chat-card">
        <div className="card-head">
          <div>
            <h2>文档咨询</h2>
            <p>回答仅依据已上传的私有文档，并附带引用来源</p>
          </div>
          <label className="toggle" title="连接数字人后自动朗读回答">
            <input
              type="checkbox"
              checked={autoSpeak}
              onChange={(event) => setAutoSpeak(event.target.checked)}
            />
            <span>自动播报</span>
          </label>
        </div>

        <div className="messages" ref={listRef}>
          {messages.length === 0 && (
            <div className="empty-chat">
              <h3>有什么可以帮您？</h3>
              <p>
                系统会先从知识库检索相关资料，再生成有据可依的回答；连接数字人后，回答将由数字人实时播报。
              </p>
              <div className="quick-list">
                {SUGGESTED_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    className="chip"
                    onClick={() => void submitQuestion(q)}
                    disabled={loading}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message) => (
            <div
              key={message.id}
              className={`msg ${message.role} ${message.error ? 'error' : ''} ${
                message.turnId && speakingTurn === message.turnId ? 'speaking' : ''
              }`}
            >
              <div className="msg-role">
                {message.role === 'user' ? '你' : '数字人'}
                {message.turnId && speakingTurn === message.turnId && (
                  <span className="eq" aria-label="正在播报">
                    <i />
                    <i />
                    <i />
                    <i />
                  </span>
                )}
              </div>
              <div className="msg-bubble">
                <div className="msg-text">{message.content}</div>
                {message.sources && message.sources.length > 0 && (
                  <SourceList sources={message.sources} />
                )}
                {message.role === 'assistant' && !message.error && (
                  <div className="msg-meta">
                    {message.latencyMs !== undefined && `耗时 ${(message.latencyMs / 1000).toFixed(2)}s`}
                    {message.model && ` · 模型 ${message.model}`}
                    {message.logId !== undefined && ` · 日志 #${message.logId}`}
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="msg assistant">
              <div className="msg-role">数字人</div>
              <div className="msg-bubble">
                <div className="typing" aria-label="检索生成中">
                  <i />
                  <i />
                  <i />
                </div>
              </div>
            </div>
          )}
        </div>

        <form className="composer" onSubmit={onSubmit}>
          <textarea
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="输入您想咨询的问题，Enter 发送，Shift+Enter 换行"
            rows={2}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                void submitQuestion(input);
              }
            }}
          />
          <button className="btn primary" type="submit" disabled={loading || !input.trim()}>
            {loading ? '检索中…' : '发送'}
          </button>
        </form>
      </section>
    </div>
  );
}
