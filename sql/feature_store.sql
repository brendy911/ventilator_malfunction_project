-- =============================================================================
-- Feature Store: таблица ключевых признаков + SQL-функции
-- =============================================================================

DROP TABLE IF EXISTS features.key_features CASCADE;
CREATE TABLE features.key_features (
    patient_id          TEXT        NOT NULL,
    "time"              TIMESTAMPTZ NOT NULL,
    ai                  DOUBLE PRECISION,
    ai_roll1h_mean      DOUBLE PRECISION,
    peak_press          DOUBLE PRECISION,
    compliance          DOUBLE PRECISION,
    sp02                DOUBLE PRECISION,
    heart_rate          DOUBLE PRECISION,
    stress_index        DOUBLE PRECISION,
    tidal_volume        DOUBLE PRECISION,
    mismatch_binary     INTEGER,
    updated_at          TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (patient_id, "time")
);

CREATE INDEX IF NOT EXISTS idx_key_features_patient_time
    ON features.key_features (patient_id, "time" DESC);

CREATE OR REPLACE FUNCTION features.populate_key_features(
    p_patient_id TEXT DEFAULT NULL,
    p_from       TIMESTAMPTZ DEFAULT NULL,
    p_to         TIMESTAMPTZ DEFAULT NULL
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    inserted_rows INTEGER;
BEGIN
    INSERT INTO features.key_features (
        patient_id, "time", ai, ai_roll1h_mean, peak_press,
        compliance, sp02, heart_rate, stress_index,
        tidal_volume, mismatch_binary
    )
    SELECT
        vf.patient_id,
        vf."time",
        vf."AI"                 AS ai,
        vf."AI_roll1h_mean",
        vf.peak_press,
        vf.compliance,
        vf.sp02,
        vf.heart_rate,
        vf.stress_index,
        vf.tidal_volume,
        vf.mismatch_binary
    FROM features.ventilator_features vf
    WHERE (p_patient_id IS NULL OR vf.patient_id = p_patient_id)
      AND (p_from IS NULL OR vf."time" >= p_from)
      AND (p_to   IS NULL OR vf."time" <= p_to)
    ON CONFLICT (patient_id, "time") DO UPDATE SET
        ai             = EXCLUDED.ai,
        ai_roll1h_mean = EXCLUDED.ai_roll1h_mean,
        peak_press     = EXCLUDED.peak_press,
        compliance     = EXCLUDED.compliance,
        sp02           = EXCLUDED.sp02,
        heart_rate     = EXCLUDED.heart_rate,
        stress_index   = EXCLUDED.stress_index,
        tidal_volume   = EXCLUDED.tidal_volume,
        mismatch_binary= EXCLUDED.mismatch_binary,
        updated_at     = NOW();

    GET DIAGNOSTICS inserted_rows = ROW_COUNT;
    RETURN inserted_rows;
END;
$$;

CREATE OR REPLACE FUNCTION features.get_latest_features(
    p_patient_id TEXT,
    p_limit      INTEGER DEFAULT 10
)
RETURNS TABLE (
    patient_id TEXT,
    "time" TIMESTAMPTZ,
    ai DOUBLE PRECISION,
    ai_roll1h_mean DOUBLE PRECISION,
    peak_press DOUBLE PRECISION,
    compliance DOUBLE PRECISION,
    sp02 DOUBLE PRECISION,
    heart_rate DOUBLE PRECISION,
    stress_index DOUBLE PRECISION,
    tidal_volume DOUBLE PRECISION,
    mismatch_binary INTEGER
)
LANGUAGE sql
AS $$
    SELECT patient_id, "time", ai, ai_roll1h_mean, peak_press,
           compliance, sp02, heart_rate, stress_index,
           tidal_volume, mismatch_binary
    FROM features.key_features
    WHERE patient_id = p_patient_id
    ORDER BY "time" DESC
    LIMIT p_limit;
$$;