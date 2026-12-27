"""Physics verification: conservation, ε-NTU bounds, monotonicity, property sanity."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from physics.cold_plate import steady_junction_temperature, throttle_fraction
from physics.heat_exchanger import cdu_hx_ua, counterflow_duty, effectiveness_counterflow
from physics.hydraulics import (
    estimate_pump_health,
    pump_power,
    solve_operating_point,
    speed_for_flow,
    tcs_pressure_drop,
)
from physics.kpis import CoolingPower, compute_kpis
from physics.loop_model import LoopInputs, LoopModel
from physics.manifold import tray_flow_fractions
from physics.params import DEFAULT_PARAMS, LPM_PER_M3_S
from physics.plant import facility_plant
from physics.properties import PG30, WATER
from physics.psychrometrics import wet_bulb_stull

ENERGY_TOLERANCE = 1e-3  # design target: balances close to better than 0.1 %
STEADY_HORIZON_S = 30_000.0  # > 80 facility-loop time constants


def make_inputs(
    it_w: float = 150e3,
    flow_lpm: float = 230.0,
    valve: float = 1.0,
    plant_setpoint_c: float = 29.0,
    t_db_c: float = 22.0,
    rh_pct: float = 50.0,
    fouling: float = 0.0,
    health: float = 1.0,
) -> LoopInputs:
    params = DEFAULT_PARAMS
    flow = flow_lpm / LPM_PER_M3_S
    dp = float(tcs_pressure_drop(flow, 38.0, params.hydraulics).total_pa)
    speed = float(speed_for_flow(flow, health, 38.0, params.hydraulics, params.pump))
    shaft = pump_power(flow, dp, speed, health, params.pump).shaft_w
    return LoopInputs(
        it_demand_w=it_w,
        flow_m3_s=flow,
        valve_position=valve,
        plant_setpoint_c=plant_setpoint_c,
        t_dry_bulb_c=t_db_c,
        t_wet_bulb_c=float(wet_bulb_stull(t_db_c, rh_pct)),
        tcs_pump_shaft_w=shaft,
        hx_fouling=fouling,
    )


def run_to_steady_state(model: LoopModel, inputs: LoopInputs) -> np.ndarray:
    return model.integrate(model.initial_state(55.0, 40.0, 32.0, 29.0), STEADY_HORIZON_S, inputs)


def relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / abs(expected)


@pytest.fixture(scope="module")
def model() -> LoopModel:
    return LoopModel(DEFAULT_PARAMS, rtol=1e-9)


@pytest.fixture(scope="module")
def steady(model):
    inputs = make_inputs()
    state = run_to_steady_state(model, inputs)
    return state, inputs, model.algebraics(state, inputs)


class TestSteadyStateEnergyBalance:
    def test_state_is_actually_steady(self, model, steady):
        state, inputs, _ = steady
        assert np.max(np.abs(model.derivatives(0.0, state, inputs)[: model.i_energy])) < 1e-6

    def test_rack_heat_equals_m_cp_delta_t(self, model, steady):
        state, _, alg = steady
        temps = model.temperatures(state)
        t_return, t_supply = temps.return_c, temps.supply_c
        mean_cp = float(PG30.specific_heat(0.5 * (t_return + t_supply)))
        q_advected = alg.mass_flow_kg_s * mean_cp * (t_return - t_supply)
        assert relative_error(q_advected, alg.it_power_w) < ENERGY_TOLERANCE

    def test_cdu_duty_equals_it_heat_plus_pump_work(self, steady):
        _, inputs, alg = steady
        assert relative_error(alg.q_hx_w, alg.it_power_w + inputs.tcs_pump_shaft_w) < ENERGY_TOLERANCE

    def test_facility_side_carries_cdu_duty(self, model, steady):
        state, _, alg = steady
        cw = model.facility_flow_kg_s * WATER.specific_heat_j_per_kg_k
        q_water = cw * (alg.t_facility_return_c - model.temperatures(state).facility_c)
        assert relative_error(q_water, alg.q_hx_w) < ENERGY_TOLERANCE

    def test_plant_rejects_cdu_duty_plus_facility_pump_work(self, model, steady):
        _, _, alg = steady
        rejected = float(alg.plant.rejected_w)
        assert relative_error(rejected, alg.q_hx_w + model.fws_pump_shaft_w) < ENERGY_TOLERANCE

    def test_whole_system_balance(self, model, steady):
        _, inputs, alg = steady
        heat_in = alg.it_power_w + inputs.tcs_pump_shaft_w + model.fws_pump_shaft_w
        assert relative_error(float(alg.plant.rejected_w), heat_in) < ENERGY_TOLERANCE

    def test_coolant_never_hotter_than_chip(self, model, steady):
        state, _, _ = steady
        temps = model.temperatures(state)
        assert temps.supply_c < temps.return_c < temps.chip_c.min()


def test_transient_energy_bookkeeping_closes(model):
    """IT heat + pump work - rejected heat must equal the change in stored energy."""
    schedule = [
        make_inputs(it_w=85e3, valve=0.6),
        make_inputs(it_w=150e3, valve=0.9, t_db_c=30.0),
        make_inputs(it_w=150e3, valve=1.0, t_db_c=38.0, rh_pct=35.0, plant_setpoint_c=27.0),
        make_inputs(it_w=120e3, flow_lpm=170.0, valve=1.0, fouling=0.4, t_db_c=38.0, rh_pct=35.0),
        # winter with the booster heat pump: the loop's balance uses the heat taken from the facility water
        replace(make_inputs(it_w=150e3, valve=1.0, t_db_c=-5.0, rh_pct=80.0), dh_mode="booster"),
    ]
    start = model.initial_state(45.0, 36.0, 30.0, 27.0)
    state = start.copy()
    for inputs in schedule:
        for _ in range(300):
            state = model.integrate(state, 1.0, inputs)

    e_it, e_tcs_pump, e_hx, e_rejected, e_fws_pump = model.energies(state)
    delta_stored = model.stored_energy_j(state) - model.stored_energy_j(start)
    imbalance = (e_it + e_tcs_pump + e_fws_pump) - e_rejected - delta_stored
    assert abs(imbalance) / (e_it + e_tcs_pump) < ENERGY_TOLERANCE

    # the TCS loop alone must close too: IT heat + pump work - CDU duty = ΔU of rack-side masses
    end, begin = model.temperatures(state), model.temperatures(start)
    tcs_stored_delta = delta_stored - model.facility_capacity_j_per_k * (end.facility_c - begin.facility_c)
    assert abs(e_it + e_tcs_pump - e_hx - tcs_stored_delta) / e_it < ENERGY_TOLERANCE
    assert abs(end.chip_mean_c - begin.chip_mean_c) > 1.0  # the run really was transient


def blocked_tray(tray: int, share: float) -> np.ndarray:
    blockage = np.zeros(DEFAULT_PARAMS.rack.n_trays)
    blockage[tray] = share
    return blockage


class TestTrayResolution:
    def test_equal_trays_reproduce_the_lumped_rack(self, model):
        single = LoopModel(replace(DEFAULT_PARAMS, rack=replace(DEFAULT_PARAMS.rack, n_trays=1)), rtol=1e-9)
        resolved, lumped = model.initial_state(45.0, 36.0, 30.0, 27.0), single.initial_state(45.0, 36.0, 30.0, 27.0)
        for inputs in (make_inputs(it_w=85e3, valve=0.7), make_inputs(it_w=150e3, flow_lpm=170.0)):
            for _ in range(150):
                resolved = model.integrate(resolved, 1.0, inputs)
                lumped = single.integrate(lumped, 1.0, inputs)
        a, b = model.temperatures(resolved), single.temperatures(lumped)
        assert np.allclose(a.chip_c, b.chip_c[0], atol=1e-6)
        assert (a.return_c, a.supply_c, a.facility_c) == pytest.approx((b.return_c, b.supply_c, b.facility_c), abs=1e-6)
        assert np.allclose(model.energies(resolved), single.energies(lumped), rtol=1e-9)

    def test_energy_closes_with_uneven_shares_and_a_blocked_plate(self, model):
        blockage = blocked_tray(11, 0.5)
        shares = tray_flow_fractions(DEFAULT_PARAMS, 230.0, 38.0, "U", tuple(blockage))
        start = model.initial_state(45.0, 36.0, 30.0, 27.0)
        state = start.copy()
        for it_w in (85e3, 150e3):
            inputs = replace(make_inputs(it_w=it_w), tray_flow_fractions=shares, tray_blockage=blockage)
            for _ in range(300):
                state = model.integrate(state, 1.0, inputs)
        e_it, e_tcs_pump, _, e_rejected, e_fws_pump = model.energies(state)
        delta_stored = model.stored_energy_j(state) - model.stored_energy_j(start)
        assert abs(e_it + e_tcs_pump + e_fws_pump - e_rejected - delta_stored) / e_it < ENERGY_TOLERANCE

    def test_tray_outlets_mix_to_the_return_temperature(self, model):
        shares = tray_flow_fractions(DEFAULT_PARAMS, 230.0, 38.0, "Z")
        inputs = replace(make_inputs(), tray_flow_fractions=shares)
        state = run_to_steady_state(model, inputs)
        alg = model.algebraics(state, inputs)
        mixed = PG30.temperature_from_enthalpy(np.dot(shares, PG30.enthalpy(alg.tray_outlet_c)))
        assert float(mixed) == pytest.approx(model.temperatures(state).return_c, abs=1e-6)

    def test_blocked_plate_makes_its_tray_the_hot_spot_and_only_it_throttles(self, model):
        blockage = blocked_tray(11, 0.5)
        shares = tray_flow_fractions(DEFAULT_PARAMS, 230.0, 38.0, "U", tuple(blockage))
        inputs = replace(make_inputs(plant_setpoint_c=35.0), tray_flow_fractions=shares, tray_blockage=blockage)
        state = run_to_steady_state(model, inputs)
        chip = model.temperatures(state).chip_c
        throttle = model.algebraics(state, inputs).tray_throttle
        assert int(np.argmax(chip)) == 11
        assert chip[11] - np.median(chip) > 8.0
        assert throttle[11] < 0.99
        assert np.all(np.delete(throttle, 11) == 1.0)

    def test_aged_thermal_interface_adds_its_conduction_drop(self, model):
        clean = model.temperatures(run_to_steady_state(model, make_inputs()))
        aged = model.temperatures(run_to_steady_state(model, replace(make_inputs(), conduction_scale=1.4)))
        rack = DEFAULT_PARAMS.rack
        extra_drop = 150e3 / rack.n_packages * 0.4 * rack.r_conduction_k_per_w  # P_package x ΔR
        # the coolant side is unchanged, so the supply and return settle where they did
        assert aged.return_c == pytest.approx(clean.return_c, abs=0.05)
        # in series with the cold plate the extra resistance adds P ΔR; the ε-NTU closure only adds a
        # second-order term (NTU ≈ 0.3 here)
        assert aged.chip_max_c - clean.chip_max_c == pytest.approx(extra_drop, rel=0.03)

    def test_clean_u_rack_runs_warmest_at_the_top(self, model):
        shares = tray_flow_fractions(DEFAULT_PARAMS, 230.0, 38.0, "U")
        state = run_to_steady_state(model, replace(make_inputs(), tray_flow_fractions=shares))
        chip = model.temperatures(state).chip_c
        assert int(np.argmax(chip)) == DEFAULT_PARAMS.rack.n_trays - 1
        assert 0.0 < chip.max() - chip.mean() < 1.0


class TestEffectivenessNtu:
    @settings(max_examples=400, deadline=None)
    @given(ntu=st.floats(1e-4, 20.0), capacity_ratio=st.floats(0.0, 1.0))
    def test_bounded_between_zero_and_one(self, ntu, capacity_ratio):
        effectiveness = float(effectiveness_counterflow(ntu, capacity_ratio))
        assert 0.0 < effectiveness < 1.0

    def test_known_limits(self):
        assert float(effectiveness_counterflow(0.0, 0.5)) == 0.0
        assert float(effectiveness_counterflow(2.0, 0.0)) == pytest.approx(1.0 - np.exp(-2.0))
        assert float(effectiveness_counterflow(2.0, 1.0)) == pytest.approx(2.0 / 3.0)
        assert float(effectiveness_counterflow(2.0, 1.0 - 1e-5)) == pytest.approx(2.0 / 3.0, abs=1e-4)

    def test_monotone_in_ntu_and_capacity_ratio(self):
        ntu = np.linspace(0.05, 8.0, 200)
        for cr in (0.0, 0.3, 0.8, 1.0):
            assert np.all(np.diff(effectiveness_counterflow(ntu, cr)) > 0.0)
        cr = np.linspace(0.0, 1.0, 101)
        assert np.all(np.diff(effectiveness_counterflow(2.5, cr)) < 0.0)

    def test_cdu_hx_bounded_over_operating_envelope(self):
        hot_flow, valve, t_hot = np.meshgrid(np.linspace(1.0, 6.0, 12), np.linspace(0.02, 1.0, 12), [30.0, 45.0, 60.0])
        cold_flow = valve * DEFAULT_PARAMS.facility.water_flow_kg_s
        ua = cdu_hx_ua(hot_flow, cold_flow, t_hot, 25.0, DEFAULT_PARAMS.cdu_hx)
        _, effectiveness = counterflow_duty(
            ua, hot_flow * PG30.specific_heat(t_hot), cold_flow * WATER.specific_heat_j_per_kg_k, t_hot, 25.0
        )
        assert np.all((effectiveness > 0.0) & (effectiveness < 1.0))

    def test_fouling_reduces_conductance_by_the_injected_resistance(self):
        hx = DEFAULT_PARAMS.cdu_hx
        clean = float(cdu_hx_ua(3.9, 4.5, 38.0, 32.0, hx))
        fouled = float(cdu_hx_ua(3.9, 4.5, 38.0, 32.0, hx, fouling_fraction=0.4))
        assert clean / fouled == pytest.approx(1.4)
        assert clean == pytest.approx(hx.ua_ref_w_per_k, rel=1e-6)


@pytest.fixture(scope="module")
def flow_sweep(model):
    results = []
    for flow_lpm in (140.0, 180.0, 230.0, 280.0, 330.0):
        inputs = make_inputs(it_w=120e3, flow_lpm=flow_lpm, valve=1.0)
        results.append((flow_lpm, run_to_steady_state(model, inputs)))
    return results


class TestMonotonicity:
    def test_higher_flow_reduces_rack_delta_t(self, model, flow_sweep):
        temps = [model.temperatures(state) for _, state in flow_sweep]
        assert np.all(np.diff([t.return_c - t.supply_c for t in temps]) < 0.0)

    def test_higher_flow_reduces_junction_rise_over_inlet(self, model, flow_sweep):
        temps = [model.temperatures(state) for _, state in flow_sweep]
        assert np.all(np.diff([t.chip_max_c - t.supply_c for t in temps]) < 0.0)

    def test_steady_junction_formula_matches_ode(self, model, flow_sweep):
        flow_lpm, state = flow_sweep[2]
        inputs = make_inputs(it_w=120e3, flow_lpm=flow_lpm)
        mass_flow = model.algebraics(state, inputs).mass_flow_kg_s
        temps = model.temperatures(state)
        predicted = steady_junction_temperature(
            120e3, temps.supply_c, mass_flow, PG30.specific_heat(temps.supply_c), flow_lpm, DEFAULT_PARAMS.rack
        )
        assert float(predicted) == pytest.approx(temps.chip_max_c, abs=0.01)

    def test_pump_power_grows_with_flow(self):
        params = DEFAULT_PARAMS
        powers = []
        for flow_lpm in (120.0, 180.0, 240.0, 300.0):
            flow = flow_lpm / LPM_PER_M3_S
            dp = float(tcs_pressure_drop(flow, 38.0, params.hydraulics).total_pa)
            speed = float(speed_for_flow(flow, 1.0, 38.0, params.hydraulics, params.pump))
            powers.append(pump_power(flow, dp, speed, 1.0, params.pump).electrical_w)
        assert np.all(np.diff(powers) > 0.0)
        # a mostly-quadratic system curve puts the power ratio between the square and cube laws
        flow_ratio = 300.0 / 120.0
        assert flow_ratio**2 < powers[3] / powers[0] < flow_ratio**3

    def test_warmer_coolant_lowers_pressure_drop(self):
        flow = 230.0 / LPM_PER_M3_S
        cold = float(tcs_pressure_drop(flow, 25.0, DEFAULT_PARAMS.hydraulics).total_pa)
        warm = float(tcs_pressure_drop(flow, 45.0, DEFAULT_PARAMS.hydraulics).total_pa)
        assert warm < cold


class TestPump:
    def test_impeller_degradation_cuts_flow_by_roughly_a_quarter(self):
        params = DEFAULT_PARAMS
        healthy = solve_operating_point(0.9, 1.0, 38.0, params.hydraulics, params.pump)
        degraded = solve_operating_point(0.9, 0.75, 38.0, params.hydraulics, params.pump)
        # exactly 0.75 for a purely quadratic system curve; the laminar cold-plate term makes it worse
        assert 0.68 < degraded / healthy < 0.76

    def test_health_estimate_inverts_pump_curve(self):
        params = DEFAULT_PARAMS
        flow = solve_operating_point(0.85, 0.75, 38.0, params.hydraulics, params.pump)
        dp = float(tcs_pressure_drop(flow, 38.0, params.hydraulics).total_pa)
        assert estimate_pump_health(flow, dp, 0.85, params.pump) == pytest.approx(0.75, abs=1e-6)


class TestProperties:
    @pytest.mark.parametrize(
        ("t_c", "rho", "cp", "k", "mu_mpas"),
        [(0.0, 1041, 3820, 0.417, 7.81), (25.0, 1026, 3890, 0.446, 2.78), (50.0, 1011, 3950, 0.467, 1.33),
         (100.0, 981, 4090, 0.489, 0.51)],
    )
    def test_pg30_reproduces_datasheet(self, t_c, rho, cp, k, mu_mpas):
        assert float(PG30.density(t_c)) == pytest.approx(rho, rel=0.003)
        assert float(PG30.specific_heat(t_c)) == pytest.approx(cp, rel=0.005)
        assert float(PG30.conductivity(t_c)) == pytest.approx(k, rel=0.02)
        assert float(PG30.viscosity(t_c)) * 1e3 == pytest.approx(mu_mpas, rel=0.03)

    def test_enthalpy_round_trip(self):
        temperatures = np.linspace(0.0, 90.0, 37)
        assert np.allclose(PG30.temperature_from_enthalpy(PG30.enthalpy(temperatures)), temperatures, atol=1e-9)

    def test_water_reference_points(self):
        assert float(WATER.density(4.0)) == pytest.approx(999.97, abs=0.05)
        assert float(WATER.density(40.0)) == pytest.approx(992.2, abs=0.3)
        assert float(WATER.viscosity(20.0)) == pytest.approx(1.002e-3, rel=0.02)

    def test_wet_bulb(self):
        assert float(wet_bulb_stull(20.0, 50.0)) == pytest.approx(13.7, abs=0.2)
        t_db, rh = np.meshgrid(np.linspace(-10.0, 45.0, 12), np.linspace(10.0, 95.0, 10))
        assert np.all(wet_bulb_stull(t_db, rh) <= t_db + 0.3)


class TestPlant:
    def test_rejection_matches_water_temperature_drop(self):
        out = facility_plant(41.0, 29.0, 38.0, 24.5, 4.5, DEFAULT_PARAMS)
        cw = 4.5 * WATER.specific_heat_j_per_kg_k
        assert float(out.rejected_w) == pytest.approx(cw * (41.0 - float(out.t_outlet_c)), rel=1e-9)

    def test_never_overcools_and_never_heats(self):
        t_return = np.linspace(20.0, 60.0, 41)
        out = facility_plant(t_return, 30.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS)
        assert np.all(out.t_outlet_c >= np.minimum(t_return, 30.0) - 1e-9)
        assert np.all(out.t_outlet_c <= t_return + 1e-9)

    def test_chiller_cop_falls_with_ambient_and_respects_carnot(self):
        # saturated air (t_wb = t_db) so adiabatic pads cannot take the load off the chiller
        ambient = np.linspace(30.0, 45.0, 7)
        out = facility_plant(36.0, 30.0, ambient, ambient, 4.5, DEFAULT_PARAMS)
        assert np.all(out.chiller_w > 0.0)
        assert not np.any(out.chiller_saturated)
        assert np.all(np.diff(out.chiller_cop) <= 1e-12)
        t_evap_k = out.t_outlet_c - 5.0 + 273.15
        carnot = t_evap_k / (ambient + 12.0 + 273.15 - t_evap_k)
        assert np.all(out.chiller_cop <= carnot)

    def test_warmer_return_recovers_more_heat_in_winter(self):
        cool = facility_plant(36.0, 28.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS)
        warm = facility_plant(44.0, 36.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS)
        assert float(warm.district_heating_w) > float(cool.district_heating_w)


class TestBoosterHeatPump:
    def test_delivered_heat_is_source_heat_plus_compressor_work(self):
        t_return = np.linspace(32.0, 50.0, 10)
        out = facility_plant(t_return, 30.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS, dh_mode="booster")
        assert np.all(out.heat_pump_power_w > 0.0)
        assert np.allclose(out.heat_delivered_w, out.district_heating_w + out.heat_pump_power_w, rtol=1e-12)
        # the facility-water side still closes on the source heat
        cw = 4.5 * WATER.specific_heat_j_per_kg_k
        assert np.allclose(out.rejected_w, cw * (t_return - out.t_outlet_c), rtol=1e-9)

    def test_cop_stays_below_carnot_and_rises_with_source_temperature(self):
        dh = DEFAULT_PARAMS.district_heating
        t_return = np.linspace(32.0, 50.0, 10)
        out = facility_plant(t_return, 30.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS, dh_mode="booster")
        cw = 4.5 * WATER.specific_heat_j_per_kg_k
        t_evap_k = t_return - out.district_heating_w / cw - dh.booster_evaporator_approach_k + 273.15
        t_cond_k = dh.booster_supply_temperature_c + dh.booster_condenser_approach_k + 273.15
        assert np.all(out.heat_pump_cop < t_cond_k / (t_cond_k - t_evap_k))
        # while the pump can cool the water all the way to the setpoint, the evaporator sits at the
        # setpoint and the COP is flat; once the network's demand is the limit, warmer water helps
        assert np.all(np.diff(out.heat_pump_cop) >= -1e-12)
        assert out.heat_pump_cop[-1] > out.heat_pump_cop[0] + 1.0

    def test_never_cools_below_the_setpoint(self):
        t_return = np.linspace(20.0, 60.0, 41)
        out = facility_plant(t_return, 30.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS, dh_mode="booster")
        assert np.all(out.t_outlet_c >= np.minimum(t_return, 30.0) - 1e-9)
        assert np.all(out.heat_pump_power_w[t_return <= 30.0] == 0.0)

    def test_booster_sells_more_heat_than_the_direct_exchanger_in_winter(self):
        direct = facility_plant(40.0, 30.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS)
        booster = facility_plant(40.0, 30.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS, dh_mode="booster")
        assert float(booster.heat_delivered_w) > float(direct.heat_delivered_w)
        assert float(direct.heat_pump_power_w) == 0.0

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError, match="district-heating mode"):
            facility_plant(40.0, 30.0, -5.0, -6.0, 4.5, DEFAULT_PARAMS, dh_mode="steam")

    def test_kpis_book_the_heat_pump_against_the_heat_it_sells(self):
        cooling = CoolingPower(tcs_pump_w=900.0, fws_pump_w=1000.0, fan_w=300.0, chiller_w=0.0)
        plain = compute_kpis(100e3, cooling, 50e3, 0.0, 70.0, DEFAULT_PARAMS.rack, DEFAULT_PARAMS.economics)
        boosted = compute_kpis(100e3, cooling, 80e3, 0.0, 70.0, DEFAULT_PARAMS.rack, DEFAULT_PARAMS.economics,
                               heat_pump_w=16e3, high_grade_heat=True)
        assert boosted.ppue == plain.ppue  # pPUE stays a cooling metric
        assert boosted.ere < plain.ere < plain.ppue
        assert boosted.net_cost_per_h < plain.net_cost_per_h


def test_throttling_curve():
    rack = DEFAULT_PARAMS.rack
    assert float(throttle_fraction(rack.t_throttle_c - 1.0, rack)) == 1.0
    assert float(throttle_fraction(rack.t_throttle_c + 3.0, rack)) == pytest.approx(0.75)
    assert float(throttle_fraction(rack.t_throttle_c + 30.0, rack)) == rack.throttle_min_fraction
