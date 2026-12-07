/// <reference lib="webworker" />
import { expose, transfer } from 'comlink';
import type { NN2DConfig } from './config';
import { createSession, type EpochMetrics } from './train';

let session: ReturnType<typeof createSession> | null = null;

function frame() {
  const s = session!;
  const grid = s.grid();
  const network = s.snapshot();
  const buffers = [grid.buffer, ...network.neurons.flat().map((n) => n.buffer), ...network.weights.map((w) => w.buffer)];
  return { grid, network, final: s.final(), buffers };
}

const api = {
  init(cfg: NN2DConfig, seed: number) {
    session = createSession(cfg, seed);
    const { buffers, ...f } = frame();
    return transfer({ train: session.train, test: session.test, ...f }, buffers);
  },
  /** Trains n epochs, returning per-epoch metrics plus a fresh visualization frame. */
  step(n: number) {
    if (!session) throw new Error('Session not initialized');
    const history: EpochMetrics[] = [];
    for (let i = 0; i < n; i++) history.push(session.trainEpoch());
    const { buffers, ...f } = frame();
    return transfer({ history, ...f }, buffers);
  },
};

export type TrainerApi = typeof api;
export type Frame = Omit<ReturnType<typeof frame>, 'buffers'>;
expose(api);
