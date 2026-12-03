// Safe to commit: the project URL and the publishable (anon) key are meant to be public.
// Every table is read-only to this key because load_csvs.py turns on row level security.
// Never put the database password or the secret (service_role) key in this file.
window.APP_CONFIG = {
  SUPABASE_URL: "https://supabase.com/dashboard/project/vczkfuszshdsuxxrbyxj",
  SUPABASE_ANON_KEY: "sb_publishable__LghaXMssMcK-zDvOkTdPg_Do6PKHFD"
};
