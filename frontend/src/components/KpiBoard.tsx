import { fixed, signed, simClock } from "../lib/format";
import type { Frame, Telemetry } from "../lib/types";

interface Row {
  label: string;
  unit: string;
  digits: number;
  value: (t: Telemetry) => number;
  showPercent?: boolean;
}

const ROWS: Row[] = [
  { label: "Cooling power", unit: "kW", digits: 2, value: (t) => t.cooling_kw, showPercent: true },
  { label: "pPUE", unit: "", digits: 3, value: (t) => t.ppue },
  { label: "Margin to throttling", unit: "K", digits: 1, value: (t) => t.margin_k },
  { label: "Hottest tray above median", unit: "K", digits: 1, value: (t) => t.hotspot_k },
  { label: "Tray flow spread", unit: "%", digits: 1, value: (t) => t.flow_spread_pct },
  { label: "Water use", unit: "L/kWh", digits: 2, value: (t) => t.wue },
  { label: "Heat sold", unit: "kW", digits: 1, value: (t) => t.dh_kw },
  { label: "Energy reuse effectiveness", unit: "", digits: 3, value: (t) => t.ere },
  { label: "Net energy cost", unit: "$/h", digits: 2, value: (t) => t.cost_per_h },
  { label: "Supply temperature", unit: "°C", digits: 1, value: (t) => t.t_supply },
  { label: "Pump flow", unit: "L/min", digits: 0, value: (t) => t.flow_lpm },
];

function ControllerHeading({ color, name }: { color: string; name: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-[12.5px] text-muted">
      <span className="inline-block h-[3px] w-3.5 rounded-full" style={{ background: color }} aria-hidden />
      {name}
    </span>
  );
}

export function KpiBoard({ frame }: { frame: Frame }) {
  const baseline = frame.plants.baseline;
  const mpc = frame.plants.mpc;
  const totalsBase = baseline.totals;
  const totalsMpc = mpc.totals;
  const savedKwh = totalsBase.cooling_kwh - totalsMpc.cooling_kwh;
  const savedPct = totalsBase.cooling_kwh > 0 ? (100 * savedKwh) / totalsBase.cooling_kwh : 0;

  return (
    <section className="panel flex flex-col gap-4 p-4" aria-label="Key performance indicators">
      <div>
        <h2 className="text-[15px] font-semibold">Baseline vs AI MPC</h2>
        <p className="text-[12.5px] text-muted">Live values on identical load and weather.</p>
      </div>

      <table className="w-full border-collapse text-[13px]">
        <thead>
          <tr className="text-left">
            <th className="pb-2 font-normal" scope="col"><span className="sr-only">Metric</span></th>
            <th className="pb-2 text-right font-normal" scope="col"><ControllerHeading color="#12a08f" name="Baseline" /></th>
            <th className="pb-2 text-right font-normal" scope="col"><ControllerHeading color="#a985f5" name="MPC" /></th>
            <th className="pb-2 text-right font-normal text-[12.5px] text-muted" scope="col">Δ</th>
          </tr>
        </thead>
        <tbody>
          {ROWS.map((row) => {
            const base = row.value(baseline);
            const ai = row.value(mpc);
            const delta = ai - base;
            const deltaText = row.showPercent && base !== 0
              ? `${signed((100 * delta) / base, 0)} %`
              : signed(delta, row.digits);
            return (
              <tr key={row.label} className="border-t border-line/70">
                <th scope="row" className="py-1.5 text-left font-normal text-muted">
                  {row.label}
                  {row.unit && <span className="text-faint"> {row.unit}</span>}
                </th>
                <td className="readout py-1.5 text-right">{fixed(base, row.digits)}</td>
                <td className="readout py-1.5 text-right">{fixed(ai, row.digits)}</td>
                <td className="readout py-1.5 text-right text-muted">{deltaText}</td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <div className="rounded-lg bg-raised px-3 py-3">
        <p className="text-[12.5px] text-muted">Since session start, {simClock(totalsBase.sim_s)} simulated</p>
        <p className="readout mt-1 text-[22px] font-semibold leading-tight">
          {fixed(savedPct, 0)} % less cooling energy
        </p>
        <p className="readout mt-1 text-[12.5px] text-muted">
          {fixed(totalsBase.cooling_kwh, 2)} kWh baseline, {fixed(totalsMpc.cooling_kwh, 2)} kWh MPC, $
          {fixed(totalsBase.cost - totalsMpc.cost, 2)} saved, {fixed(totalsMpc.heat_recovered_kwh - totalsBase.heat_recovered_kwh, 1)} kWh
          more heat sold
        </p>
      </div>
    </section>
  );
}
