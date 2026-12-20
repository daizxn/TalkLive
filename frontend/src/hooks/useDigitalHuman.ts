/** 数字人 WebRTC 连接与播报状态 Hook。 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { DigitalHumanClient, type AvatarPlaybackState, type ServerMessage } from '../lib/rtc';

export type ConnectionState = 'disconnected' | 'connecting' | 'connected' | 'failed';

export function useDigitalHuman() {
  const clientRef = useRef<DigitalHumanClient | null>(null);
  if (!clientRef.current) clientRef.current = new DigitalHumanClient();
  const client = clientRef.current;

  const [connection, setConnection] = useState<ConnectionState>('disconnected');
  const [playback, setPlayback] = useState<AvatarPlaybackState>('idle');
  const [subtitle, setSubtitle] = useState('');
  const [speakingTurn, setSpeakingTurn] = useState<string | null>(null);
  const [durationMs, setDurationMs] = useState(0);
  const [lastError, setLastError] = useState<string | null>(null);

  const resetPlayback = useCallback(() => {
    setPlayback('idle');
    setSubtitle('');
    setSpeakingTurn(null);
  }, []);

  useEffect(() => {
    const offs = [
      client.on('connection', (msg: ServerMessage) => {
        const state = String(msg.state ?? '');
        if (state === 'connected') {
          setConnection('connected');
        } else if (state === 'failed') {
          setConnection('failed');
          setLastError('WebRTC 连接失败，请检查网络后重试');
          resetPlayback();
        } else if (state === 'closed' || state === 'disconnected') {
          setConnection((prev) => (prev === 'failed' ? prev : 'disconnected'));
          if (state === 'closed') resetPlayback();
        }
      }),
      client.on('state', (msg: ServerMessage) => {
        const state = String(msg.state ?? 'idle');
        if (state === 'idle') {
          resetPlayback();
          return;
        }
        setPlayback(state === 'speaking' ? 'speaking' : 'preparing');
        if (typeof msg.turn_id === 'string') setSpeakingTurn(msg.turn_id);
        if (typeof msg.duration_ms === 'number') setDurationMs(msg.duration_ms);
      }),
      client.on('subtitle', (msg: ServerMessage) => setSubtitle(String(msg.text ?? ''))),
      client.on('speaking_end', () => resetPlayback()),
      client.on('interrupted', () => resetPlayback()),
      client.on('error', (msg: ServerMessage) => {
        setLastError(String(msg.message ?? '数字人服务异常'));
        if (!msg.turn_id) resetPlayback();
      }),
    ];
    return () => offs.forEach((off) => off());
  }, [client, resetPlayback]);

  useEffect(
    () => () => {
      void client.disconnect();
    },
    [client],
  );

  const connect = useCallback(
    async (videoEl: HTMLVideoElement) => {
      setLastError(null);
      setConnection('connecting');
      resetPlayback();
      try {
        await client.connect(videoEl);
      } catch (err) {
        setConnection('failed');
        setLastError(err instanceof Error ? err.message : '连接失败');
      }
    },
    [client, resetPlayback],
  );

  const attachVideo = useCallback(
    (videoEl: HTMLVideoElement) => {
      client.attachVideo(videoEl);
    },
    [client],
  );

  const speak = useCallback(
    (turnId: string, text: string, logId?: number): boolean => {
      try {
        client.speak(turnId, text, logId);
        setLastError(null);
        return true;
      } catch (err) {
        setLastError(err instanceof Error ? err.message : '播报失败');
        return false;
      }
    },
    [client],
  );

  const interrupt = useCallback(() => {
    client.interrupt('user');
  }, [client]);

  const clearError = useCallback(() => setLastError(null), []);

  return {
    sessionId: client.sessionId,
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
    clearError,
  };
}

export type DigitalHumanController = ReturnType<typeof useDigitalHuman>;
