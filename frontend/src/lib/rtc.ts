/**
 * 数字人实时客户端：
 * WebSocket 负责信令（offer/answer/ICE）与播报控制事件（speak/interrupt/subtitle/state），
 * WebRTC 负责接收服务端推送的音频与视频轨道。
 */

export type AvatarPlaybackState = 'idle' | 'preparing' | 'speaking';

export interface ServerMessage {
  type: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  [key: string]: any;
}

function makeSessionId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID().replace(/-/g, '').slice(0, 16);
  }
  return Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
}

export class DigitalHumanClient {
  readonly sessionId = makeSessionId();

  private ws: WebSocket | null = null;
  private pc: RTCPeerConnection | null = null;
  private stream: MediaStream | null = null;
  private videoEl: HTMLVideoElement | null = null;
  private pendingCandidates: RTCIceCandidateInit[] = [];
  private listeners = new Map<string, Set<(msg: ServerMessage) => void>>();

  on(type: string, listener: (msg: ServerMessage) => void): () => void {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(listener);
    return () => {
      this.listeners.get(type)?.delete(listener);
    };
  }

  private emit(msg: ServerMessage): void {
    this.listeners.get(msg.type)?.forEach((listener) => listener(msg));
  }

  private send(payload: unknown): void {
    if (this.ws?.readyState !== WebSocket.OPEN) throw new Error('实时连接尚未就绪');
    this.ws.send(JSON.stringify(payload));
  }

  async connect(videoEl: HTMLVideoElement): Promise<void> {
    await this.disconnect();
    this.videoEl = videoEl;

    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const url = `${proto}://${window.location.host}/ws/rtc/${this.sessionId}`;
    const ws = new WebSocket(url);
    this.ws = ws;

    await new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => reject(new Error('信令连接超时')), 8000);
      ws.onopen = () => {
        window.clearTimeout(timer);
        resolve();
      };
      ws.onerror = () => {
        window.clearTimeout(timer);
        reject(new Error('无法连接信令服务'));
      };
    });

    ws.onmessage = (event: MessageEvent<string>) => {
      try {
        void this.handleMessage(JSON.parse(event.data) as ServerMessage);
      } catch {
        /* 忽略无法解析的消息 */
      }
    };
    ws.onclose = () => {
      this.cleanupPeer();
      this.emit({ type: 'connection', state: 'closed' });
    };

    const pc = new RTCPeerConnection({ iceServers: [] });
    this.pc = pc;
    pc.addTransceiver('video', { direction: 'recvonly' });
    pc.addTransceiver('audio', { direction: 'recvonly' });

    const stream = new MediaStream();
    this.stream = stream;
    pc.ontrack = (event) => {
      stream.addTrack(event.track);
      if (this.videoEl) {
        if (this.videoEl.srcObject !== stream) this.videoEl.srcObject = stream;
        void this.videoEl.play().catch(() => undefined);
      }
    };
    pc.onicecandidate = (event) => {
      if (event.candidate && this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: 'ice', candidate: event.candidate.toJSON() }));
      }
    };
    pc.onconnectionstatechange = () => {
      this.emit({ type: 'connection', state: pc.connectionState });
    };

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    this.send({ type: 'offer', sdp: offer.sdp });
  }

  /** 页面重新挂载时把已有媒体流重新绑定到 video 元素 */
  attachVideo(videoEl: HTMLVideoElement): void {
    this.videoEl = videoEl;
    if (this.stream) {
      videoEl.srcObject = this.stream;
      void videoEl.play().catch(() => undefined);
    }
  }

  private async handleMessage(msg: ServerMessage): Promise<void> {
    if (msg.type === 'answer') {
      if (!this.pc) return;
      await this.pc.setRemoteDescription({ type: 'answer', sdp: String(msg.sdp ?? '') });
      for (const candidate of this.pendingCandidates.splice(0)) {
        await this.pc.addIceCandidate(candidate).catch(() => undefined);
      }
      return;
    }
    if (msg.type === 'ice') {
      const candidate = msg.candidate as RTCIceCandidateInit | undefined;
      if (!candidate || !this.pc) return;
      if (this.pc.remoteDescription) {
        await this.pc.addIceCandidate(candidate).catch(() => undefined);
      } else {
        this.pendingCandidates.push(candidate);
      }
      return;
    }
    this.emit(msg);
  }

  /** 发送播报指令：turn_id 用于前端高亮与打断定位，log_id 关联问答日志 */
  speak(turnId: string, text: string, logId?: number): void {
    this.send({ type: 'speak', turn_id: turnId, text, log_id: logId ?? null });
  }

  interrupt(reason = 'user'): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'interrupt', reason }));
    }
  }

  private cleanupPeer(): void {
    this.pendingCandidates = [];
    if (this.pc) {
      try {
        this.pc.close();
      } catch {
        /* ignore */
      }
      this.pc = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
    if (this.videoEl) this.videoEl.srcObject = null;
  }

  async disconnect(): Promise<void> {
    const ws = this.ws;
    this.ws = null;
    if (ws) {
      ws.onclose = null;
      ws.onmessage = null;
      ws.onerror = null;
      try {
        ws.close();
      } catch {
        /* ignore */
      }
    }
    this.cleanupPeer();
  }
}
