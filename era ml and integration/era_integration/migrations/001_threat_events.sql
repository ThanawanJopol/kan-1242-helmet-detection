-- Proposed table for the three new alert types. Review against ERA's existing migrations/ before applying.
CREATE TABLE IF NOT EXISTS era_threat_events (
  id            BIGINT AUTO_INCREMENT PRIMARY KEY,
  event_type    ENUM('helmet','weapon','gesture') NOT NULL,
  camera_id     VARCHAR(64)  NOT NULL,
  class_name    VARCHAR(32)  NOT NULL,
  score         FLOAT        NOT NULL,
  track_id      INT          NULL,
  model_version VARCHAR(64)  NOT NULL,   -- checkpoint sha256 prefix or registry version
  snapshot_path VARCHAR(255) NULL,
  reviewed      TINYINT(1)   NOT NULL DEFAULT 0,
  review_result ENUM('true_positive','false_positive') NULL,  -- feeds the next training round
  created_at    TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_type_time (event_type, created_at),
  INDEX idx_camera_time (camera_id, created_at)
);
