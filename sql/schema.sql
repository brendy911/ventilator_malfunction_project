-- =============================================================================
-- Инициализация схем и Raw Layer
-- =============================================================================

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;

-- -----------------------------------------------------------------------------
-- Raw Layer: respiratory (ramic_respiratorydata.tab)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS raw.respiratory CASCADE;
CREATE TABLE raw.respiratory (
    patient_id      TEXT,
    time            TEXT,
    peak_press      TEXT,
    mean_press      TEXT,
    stress_index    TEXT,
    peak_flow       TEXT,
    resp_rate       TEXT,
    resistance      TEXT,
    compliance      TEXT,
    tidal_volume    TEXT,
    sp02            TEXT,
    mean_art_press  TEXT,
    insp_time       TEXT,
    exp_time        TEXT,
    peak_exp_flow   TEXT,
    heart_rate      TEXT,
    plat_press      TEXT,
    peep            TEXT,
    breaths         TEXT,
    vm_mode         TEXT
);

-- -----------------------------------------------------------------------------
-- Raw Layer: asynchrony (ramic_asynchronydata.tab)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS raw.asynchrony CASCADE;
CREATE TABLE raw.asynchrony (
    patient_id      TEXT,
    time            TEXT,
    dt              TEXT,
    ie              TEXT,
    rt              TEXT,
    rtbs            TEXT,
    sc              TEXT,
    pc              TEXT,
    breaths         TEXT,
    dt_breath       TEXT,
    ie_breath       TEXT,
    rt_breath       TEXT,
    rtbs_breath     TEXT,
    sc_breath       TEXT,
    pc_breath       TEXT,
    ai              TEXT
);

-- -----------------------------------------------------------------------------
-- Raw Layer: daily_clinical (ramic_dailyclinicaldata.tab)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS raw.daily_clinical CASCADE;
CREATE TABLE raw.daily_clinical (
    patient_id          TEXT,
    is_inv_vent         TEXT,
    vm_day              TEXT,
    time                TEXT,
    ph                  TEXT,
    paco2               TEXT,
    noradrenalin        TEXT,
    dopamine            TEXT,
    dobutamine          TEXT,
    midazolam           TEXT,
    propofol            TEXT,
    remifentanil        TEXT,
    clonidine           TEXT,
    dexmedetomidine     TEXT,
    morphine            TEXT,
    fentanil            TEXT,
    sofa_daily          TEXT,
    cum_fluid_balance   TEXT,
    delirium            TEXT,
    nmba                TEXT,
    rass_8h             TEXT,
    rass_16h            TEXT,
    rass_24h            TEXT
);

-- -----------------------------------------------------------------------------
-- Raw Layer: demographic (ramic_demographicdata.tab)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS raw.demographic CASCADE;
CREATE TABLE raw.demographic (
    patient_id              TEXT,
    age_range               TEXT,
    gender                  TEXT,
    apache_ii               TEXT,
    sofa_at_admission       TEXT,
    icu_stay                TEXT,
    hospital_stay           TEXT,
    days_on_mv              TEXT,
    ventilator_free_days    TEXT,
    admission_category      TEXT,
    reason_for_mv           TEXT,
    icu_mortality           TEXT,
    hospital_mortality      TEXT,
    weight                  TEXT,
    height                  TEXT
);

-- -----------------------------------------------------------------------------
-- Raw Layer: analytical (ramic_analyticaldata.tab)
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS raw.analytical CASCADE;
CREATE TABLE raw.analytical (
    patient_id              TEXT,
    time                    TEXT,
    conjugated_bilirubin    TEXT,
    creatinine              TEXT,
    hematocrit              TEXT,
    hemoglobin              TEXT,
    leukocytes              TEXT,
    platelets               TEXT,
    po2                     TEXT,
    procalcitonin           TEXT,
    total_bilirubin         TEXT,
    urea                    TEXT
);

-- -----------------------------------------------------------------------------
-- Raw Layer: Clarus train / tester
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS raw.clarus_train CASCADE;
CREATE TABLE raw.clarus_train (
    scenario_id                     TEXT,
    ventilation_stress              TEXT,
    physiological_buffer            TEXT,
    intervention_delay              TEXT,
    organ_coupling                  TEXT,
    drift_gradient                  TEXT,
    drift_velocity                  TEXT,
    drift_acceleration              TEXT,
    boundary_distance               TEXT,
    perturbation_radius             TEXT,
    collapse_trigger                TEXT,
    label_ventilator_deterioration  TEXT
);

DROP TABLE IF EXISTS raw.clarus_tester CASCADE;
CREATE TABLE raw.clarus_tester (
    scenario_id                     TEXT,
    ventilation_stress              TEXT,
    physiological_buffer            TEXT,
    intervention_delay              TEXT,
    organ_coupling                  TEXT,
    drift_gradient                  TEXT,
    drift_velocity                  TEXT,
    drift_acceleration              TEXT,
    boundary_distance               TEXT,
    perturbation_radius             TEXT,
    collapse_trigger                TEXT
);