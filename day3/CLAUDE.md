# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AI-assisted customer inquiry management system (お問い合わせ対応) built with Next.js 16 + React 19. Customers submit inquiries via a public form. A FastAPI service uses the Anthropic Python SDK to generate draft responses asynchronously. Staff review, edit, and send responses via an admin dashboard. All UI text is in Japanese.

## Commands

### Next.js (web/)

```bash
cd web
npm run dev      # Start dev server at localhost:3000
npm run build    # Production build
npm start        # Run production server
npm run lint     # ESLint (Next.js + TypeScript rules)
npm run seed     # Seed database with sample data (clears existing data first)
```

No test framework is currently configured.

### FastAPI (llm-app/)

```bash
cd llm-app
uv sync                                  # Install dependencies
uv run uvicorn app.main:app --port 8000  # Start dev server at localhost:8000
uv run ruff check .                      # Lint Python code
uv run mypy .                            # Type check
```

Uses Claude Haiku 4.5 on Amazon Bedrock (`jp.anthropic.claude-haiku-4-5-20251001-v1:0`, ap-northeast-1) by default, authenticated with AWS credentials from the default chain (EC2 instance role in the hands-on environment; `AWS_REGION` overrides the region). As a fallback when Bedrock is unavailable, setting `ANTHROPIC_API_KEY` in `llm-app/.env` switches to the Anthropic API directly (`claude-haiku-4-5-20251001`). See `.env.example` and `llm-app/app/llm.py`.

The Next.js app connects to FastAPI via `LLM_API_URL` env var (defaults to `http://localhost:8000`).

## Architecture

### Two services

- **web/** — Next.js 16 App Router: public contact form (top page `/`), admin dashboard (`/admin`), 7 API routes under `src/app/api/`, SQLite database via better-sqlite3 (WAL mode, auto-creates at `web/data/inquiries.db`)
- **llm-app/** — FastAPI + Anthropic Python SDK. `POST /api/generate` runs the Python workflow.

### Key files

- `web/src/lib/db.ts` — Database singleton, schema initialization, all CRUD operations; defines TypeScript types (`Inquiry`, `InquiryStatus`, `InquiryTopic`, `QualityScores`, `AIResponse`)
- `web/src/lib/llm.ts` — Calls FastAPI with a 180s timeout. A politeness rating of NG sets the quality alert.
- `web/src/app/api/inquiries/route.ts` — Uses Next.js 16 `after()` to trigger AI generation in background after returning immediate 200 to customer
- `llm-app/app/generate/workflow.py` — Python workflow shared by FastAPI and the evaluation runner.
- `llm-app/app/llm.py` — `ask_claude()` selects Bedrock or the direct Anthropic API and parses responses into Pydantic models.

### Python workflow (llm-app/)

3-node pipeline with conditional routing (`llm-app/app/generate/nodes/`):

```
classify_topic → [spam?] → END
                 [else] → generate_response → quality_check → END
```

- `classify_topic.py` — Claude classifies inquiry into product/development/other/spam with confidence score
- `generate_response.py` — Claude generates draft response (skipped for spam)
- `quality_check.py` — Claude evaluates politeness (OK/NG; skipped for spam)

Weave sends each workflow run and its Claude calls as OpenTelemetry spans. Open the Agents view to inspect a run. The Web app stores its `trace_id` to attach feedback from the final response to the same turn.

### Inquiry lifecycle

`processing` → `draft` → `sent`

1. Customer submits form → inquiry saved as `processing`, immediate 200 response
2. `after()` triggers LLM → AI generates response with quality scores → status becomes `draft`
3. Staff reviews on admin dashboard (auto-refreshes every 5s) → edits if needed → sends → `sent`

### API routes

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/inquiries` | Submit new inquiry (public) |
| GET | `/api/admin/inquiries` | List inquiries with status/topic filters, pagination |
| GET | `/api/admin/inquiries/[id]` | Get inquiry detail |
| POST | `/api/admin/inquiries/[id]/draft` | Save edited draft |
| POST | `/api/admin/inquiries/[id]/send` | Send response |
| POST | `/api/admin/inquiries/[id]/topic` | Update topic classification |

### UI stack

shadcn/ui components (in `web/src/components/ui/`) built on Radix UI primitives, styled with Tailwind CSS v4.

Dark mode follows the OS setting (`prefers-color-scheme`) via the CSS variables in `web/src/app/globals.css`. Use theme tokens (`bg-background`, `bg-card`, `bg-muted`, `text-muted-foreground`, `text-destructive`, ...) instead of hard-coded palette classes such as `bg-white` or `text-gray-500`, so that both themes stay readable.

## Path Aliases

TypeScript path alias `@/*` maps to `web/src/*` (configured in tsconfig.json).

## Project Notes

- このリポジトリは研修・ハンズオン教材であり、本番運用ではない。DB (`web/data/inquiries.db`) は消して再シードする選択を躊躇なく取ってよい。後方互換シム、ALTER TABLE による既存DBマイグレーション、廃止フィールドのエイリアスなどは書かない。スキーマ変更は `web/src/lib/db.ts` の `initSchema` を直接書き換えて再シードで対応する。
- 永続化したい知見・ルールはこの `CLAUDE.md` に追記する方針(memory システムは使わない)。
- code-server などで `/absproxy/3000` 配下にホストする場合は `web/.env` を作成し、`NEXT_PUBLIC_BASE_PATH=/absproxy/3000` と必要に応じて `ALLOWED_DEV_ORIGINS=*.cloudfront.net` を設定する(`web/.env.example` 参照)。ローカル開発時は `.env` を作らない。`.env*` は gitignored で、サンプルの `.env.example` のみコミット対象。
- 依存パッケージはサプライチェーン攻撃対策として **公開から 2 週間未満のバージョンを解決対象から除外** している(`llm-app/pyproject.toml` の `[tool.uv] exclude-newer = "2 weeks"`、`web/.npmrc` の `min-release-age=14`)。更新するときは `llm-app/` で `uv lock --upgrade` → `uv sync`、`web/` で `rm package-lock.json && npm install` を実行し、解決された版に `pyproject.toml` / `package.json` を `==` / 完全一致でピン留めし直す。`npm audit` に残る指摘が最新版で直っていても、公開 2 週間を過ぎるまでは取り込まれない。
- `better-sqlite3` は 12 系に留めている。13 系は同梱の prebuilt バイナリを使う設計だが、npm がロックファイル経由のインストールで `node-gyp rebuild` を起動してしまい(npm/cli#9837、WiseLibs/better-sqlite3#1516)、ビルドツールのない環境で `npm ci` が失敗する。両 issue が解決してから上げる。
- client-side fetch でアプリ内 API を叩く際は `web/src/lib/api-path.ts` の `apiPath()` を必ず経由する(basePath プレフィックスを自動付与)。`<Link>` や `useRouter` は Next.js が自動処理するので不要。サーバー側から FastAPI を叩く `LLM_API_URL` 経由の fetch には不要。
