CREATE TABLE IF NOT EXISTS songs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  seed INTEGER NOT NULL,
  cart TEXT NOT NULL,
  settings TEXT NOT NULL,
  title INTEGER NOT NULL,
  player INTEGER NOT NULL,
  stars INTEGER NOT NULL DEFAULT 0,
  UNIQUE (seed, cart, settings)
);
CREATE INDEX IF NOT EXISTS best ON songs (stars DESC, id DESC);
CREATE TABLE IF NOT EXISTS carts (cart TEXT PRIMARY KEY, songs INTEGER NOT NULL, stars INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS times (player INTEGER PRIMARY KEY, time INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS fastest ON times (time, player);
-- Emptied every night.
CREATE TABLE IF NOT EXISTS visits (
  visitor TEXT NOT NULL, kind TEXT NOT NULL, ref INTEGER NOT NULL, day TEXT NOT NULL,
  PRIMARY KEY (visitor, kind, ref)
);
CREATE INDEX IF NOT EXISTS kinds ON visits (kind);
CREATE TABLE IF NOT EXISTS keys (day TEXT PRIMARY KEY, secret TEXT NOT NULL);
-- Two brothers have set the times to beat.
INSERT INTO times (player, time) VALUES (-1, 1050), (-2, 1250) ON CONFLICT DO NOTHING;
