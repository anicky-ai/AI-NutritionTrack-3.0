-- Sinkronisasi kelas makanan baru dari datasets/deteksi-makanan-indonesia/data.yaml (v2)
-- ke tabel public.food_catalog di Supabase.
-- Nilai nutrisi (kcal, p, c, f, fiber, sugar, sodium) adalah estimasi per 100 gram,
-- mengikuti konvensi supabase_schema.sql dan app/services/vision_service.py.
--
-- Catatan normalisasi class_key di app/services/vision_service.py:
--   key = str(self.model.names[cls_id]).strip().lower().replace(" ", "_")
-- Karena itu label 'TelurGoreng' dipetakan ke class_key 'telurgoreng'.
--
-- Kelas yang SUDAH ADA di supabase_schema.sql (dilewati):
--   - ayam_goreng (Ayam Goreng)
--   - nasi_goreng (Nasi Goreng)
--   - nasi_putih (Nasi Putih)
--   - tahu_goreng (Tahu Goreng)
--   - tempe_goreng (Tempe Goreng)
--   - tumis_kangkung (Tumis Kangkung)

INSERT INTO public.food_catalog (class_key, name, default_g, kcal, p, c, f, fiber, sugar, sodium)
VALUES
    ('ikan_goreng', 'Ikan Goreng', 100, 210, 20.0, 2.0, 13.5, 0.0, 0.5, 360),
    ('mie_goreng', 'Mie Goreng', 180, 195, 5.5, 29.0, 6.5, 1.5, 3.0, 520),
    ('rendang_sapi', 'Rendang Sapi', 85, 195, 22.0, 4.5, 10.5, 1.0, 1.5, 420),
    ('telurgoreng', 'Telur Goreng', 60, 196, 13.6, 0.8, 15.0, 0.0, 0.4, 210),
    ('terong_balado', 'Terong Balado', 90, 125, 1.8, 10.5, 8.5, 3.0, 4.5, 380)
ON CONFLICT (class_key) DO NOTHING;
