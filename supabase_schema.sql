-- Run in Supabase -> SQL Editor
create table if not exists public.applications (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  title text not null,
  org text,
  kind text,
  deadline date,
  status text not null default 'Saved',
  notes text,
  created_at timestamptz not null default now()
);
alter table public.applications enable row level security;
create policy "own rows" on public.applications
  for all using (auth.uid() = user_id) with check (auth.uid() = user_id);
