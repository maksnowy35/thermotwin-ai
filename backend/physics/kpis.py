from dataclasses import dataclass

from physics.params import EconomicParams, RackParams


@dataclass(frozen=True)
class CoolingPower:
    tcs_pump_w: float
    fws_pump_w: float
    fan_w: float
    chiller_w: float

    @property
    def total_w(self) -> float:
        return self.tcs_pump_w + self.fws_pump_w + self.fan_w + self.chiller_w


@dataclass(frozen=True)
class Kpis:
    ppue: float
    wue_l_per_kwh: float
    thermal_margin_k: float
    net_cost_per_h: float
    co2_kg_per_h: float
    cooling_power_w: float
    # energy reuse effectiveness: (IT + cooling + booster - heat reused) / IT, below 1 when heat is sold
    ere: float


def compute_kpis(
    it_power_w: float,
    cooling: CoolingPower,
    recovered_heat_w: float,
    water_l_per_h: float,
    t_chip_c: float,
    rack: RackParams,
    economics: EconomicParams,
    heat_pump_w: float = 0.0,
    high_grade_heat: bool = False,
) -> Kpis:
    """`recovered_heat_w` is the heat sold. A booster heat pump's electricity is booked against that
    heat (net cost, CO2, ERE), not against cooling: pPUE stays a cooling metric."""
    it_kw = max(it_power_w, 1.0) / 1000.0
    cooling_kw = cooling.total_w / 1000.0
    recovered_kw = recovered_heat_w / 1000.0
    heat_pump_kw = heat_pump_w / 1000.0
    heat_price = economics.high_grade_heat_price_per_kwh if high_grade_heat else economics.heat_price_per_kwh
    net_cost = (
        (it_kw + cooling_kw + heat_pump_kw) * economics.electricity_price_per_kwh
        + water_l_per_h / 1000.0 * economics.water_price_per_m3
        - recovered_kw * heat_price
    )
    co2 = (
        (it_kw + cooling_kw + heat_pump_kw) * economics.grid_co2_kg_per_kwh
        - recovered_kw * economics.displaced_heat_co2_kg_per_kwh
    )
    return Kpis(
        ppue=(it_kw + cooling_kw) / it_kw,
        wue_l_per_kwh=water_l_per_h / it_kw,
        thermal_margin_k=rack.t_throttle_c - t_chip_c,
        net_cost_per_h=net_cost,
        co2_kg_per_h=co2,
        cooling_power_w=cooling.total_w,
        ere=(it_kw + cooling_kw + heat_pump_kw - recovered_kw) / it_kw,
    )
