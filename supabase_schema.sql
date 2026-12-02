-- Supabase 資料庫結構：複製整份到 Supabase Dashboard > SQL Editor 執行即可。
-- 內容：profiles、learning_progress 兩張資料表、Row Level Security 權限規則、註冊時自動建立 profile 的觸發器。

-- ============================================================
-- 1. 使用者資料 (顯示暱稱)
-- ============================================================
create table if not exists public.profiles (
    id           uuid primary key references auth.users (id) on delete cascade,
    display_name text,
    created_at   timestamptz not null default now()
);

-- ============================================================
-- 2. 學習進度：每位使用者、每個句子一筆
-- ============================================================
create table if not exists public.learning_progress (
    id          bigint generated always as identity primary key,
    user_id     uuid not null references auth.users (id) on delete cascade,
    unit_name   text not null,
    clip_id     text not null,
    best_score  numeric(5, 1) not null default 0 check (best_score between 0 and 100),
    attempts    integer not null default 0 check (attempts >= 0),
    -- 通關狀態：最高分 >= 80 (與程式內 PASS_SCORE 一致)，由資料庫自動計算
    passed      boolean generated always as (best_score >= 80) stored,
    updated_at  timestamptz not null default now(),
    unique (user_id, clip_id)
);

create index if not exists learning_progress_user_idx
    on public.learning_progress (user_id);

-- 每次更新時自動刷新 updated_at
create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists learning_progress_set_updated_at on public.learning_progress;
create trigger learning_progress_set_updated_at
    before update on public.learning_progress
    for each row execute function public.set_updated_at();

-- ============================================================
-- 3. 註冊時自動建立 profile (暱稱取自 user_metadata.display_name)
-- ============================================================
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
    insert into public.profiles (id, display_name)
    values (
        new.id,
        coalesce(new.raw_user_meta_data ->> 'display_name', split_part(new.email, '@', 1))
    )
    on conflict (id) do nothing;
    return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
    after insert on auth.users
    for each row execute function public.handle_new_user();

-- ============================================================
-- 4. Row Level Security：使用者只能存取自己的資料
-- ============================================================
alter table public.profiles          enable row level security;
alter table public.learning_progress enable row level security;

drop policy if exists "profiles_select_own" on public.profiles;
create policy "profiles_select_own" on public.profiles
    for select to authenticated
    using ((select auth.uid()) = id);

drop policy if exists "profiles_insert_own" on public.profiles;
create policy "profiles_insert_own" on public.profiles
    for insert to authenticated
    with check ((select auth.uid()) = id);

drop policy if exists "profiles_update_own" on public.profiles;
create policy "profiles_update_own" on public.profiles
    for update to authenticated
    using ((select auth.uid()) = id)
    with check ((select auth.uid()) = id);

drop policy if exists "progress_select_own" on public.learning_progress;
create policy "progress_select_own" on public.learning_progress
    for select to authenticated
    using ((select auth.uid()) = user_id);

drop policy if exists "progress_insert_own" on public.learning_progress;
create policy "progress_insert_own" on public.learning_progress
    for insert to authenticated
    with check ((select auth.uid()) = user_id);

drop policy if exists "progress_update_own" on public.learning_progress;
create policy "progress_update_own" on public.learning_progress
    for update to authenticated
    using ((select auth.uid()) = user_id)
    with check ((select auth.uid()) = user_id);

drop policy if exists "progress_delete_own" on public.learning_progress;
create policy "progress_delete_own" on public.learning_progress
    for delete to authenticated
    using ((select auth.uid()) = user_id);
