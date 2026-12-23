import type { TwinApi } from "../hooks/useTwin";
import { fixed, signed } from "../lib/format";
import type { Frame, LearningStatus } from "../lib/types";

const MIN_SAMPLES = 80;
const ACCURATE_PHYSICS_K = 0.75;

function statusLine(learning: LearningStatus, enabled: boolean, correctionK: number): string {
  if (learning.samples < MIN_SAMPLES) return `Collecting data: ${learning.samples} of ${MIN_SAMPLES} checks.`;
  if (learning.trusted && enabled) return `Correction on, adding ${signed(correctionK)} K along the plan.`;
  if (learning.trusted) return `Shadow mode: it would cut the error to ${fixed(learning.rmse_hybrid_k)} K.`;
  if (learning.rmse_physics_k <= ACCURATE_PHYSICS_K) {
    return `Physics is within ${fixed(learning.rmse_physics_k)} K, so no correction is needed.`;
  }
  return "Learning: not yet clearly better than the physics alone.";
}

function ErrorBar({ label, value, scale, color }: { label: string; value: number; scale: number; color: string }) {
  return (
    <div>
      <div className="flex items-baseline justify-between text-[13px]">
        <span className="text-muted">{label}</span>
        <span className="readout text-ink">{fixed(value, 2)} K</span>
      </div>
      <div className="mt-1 h-1.5 rounded-full bg-raised">
        <div className="h-1.5 rounded-full" style={{ width: `${Math.min(100, (100 * value) / scale)}%`, background: color }} />
      </div>
    </div>
  );
}

export function LearningCard({ frame, twin }: { frame: Frame; twin: TwinApi }) {
  const plan = frame.plants.mpc.plan;
  const learning = plan?.learning;
  const enabled = frame.mpc_learning;
  const scale = learning ? Math.max(learning.rmse_physics_k, learning.rmse_hybrid_k, 1) : 1;

  return (
    <section className="panel flex flex-col gap-3 p-4" aria-label="MPC model learning">
      <div>
        <h2 className="text-[15px] font-semibold">MPC model learning</h2>
        <p className="text-[12.5px] text-muted">
          Predicts the physics model&apos;s own junction error from what followed earlier plans.
        </p>
      </div>
      {learning ? (
        <>
          <p className="text-[12.5px] text-muted">RMS prediction error, hottest junction, over the plan horizon</p>
          <ErrorBar label="Physics alone" value={learning.rmse_physics_k} scale={scale} color="#7f8b99" />
          <ErrorBar label="With learned correction" value={learning.rmse_hybrid_k} scale={scale} color="#a985f5" />
          <p className="text-[13px] text-ink/90">{statusLine(learning, enabled, plan?.learned_correction_k ?? 0)}</p>
        </>
      ) : (
        <p className="text-[13px] text-muted">Waiting for the first plans.</p>
      )}
      <button
        type="button"
        role="switch"
        aria-checked={enabled}
        onClick={() => void twin.updateSettings({ mpc_learning: !enabled })}
        className="flex items-center justify-between gap-3 rounded-lg border border-line px-3 py-2 text-left text-[13px] hover:border-muted"
      >
        <span>
          <span className="block font-medium text-ink">Use the learned correction</span>
          <span className="block text-[12px] text-muted">Off keeps it learning in shadow mode</span>
        </span>
        <span
          aria-hidden
          className={`relative inline-block h-5 w-9 shrink-0 rounded-full transition-colors ${enabled ? "bg-[#a985f5]" : "bg-line"}`}
        >
          <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-ink transition-all ${enabled ? "left-[18px]" : "left-0.5"}`} />
        </span>
      </button>
    </section>
  );
}
