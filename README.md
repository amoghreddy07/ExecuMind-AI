# ExecuMind AI

An executive business intelligence platform powered by a coordinated team of specialized AI agents.

## Overview

ExecuMind AI simulates an executive boardroom. Instead of relying on a single AI response, a business question submitted by the user is analyzed by multiple specialized executive agents — each focused on a different lens such as finance, market position, customer sentiment, operations, and risk. Their individual analyses are then debated and consolidated into a single, structured executive report.

The goal of ExecuMind AI is to demonstrate how multi-agent orchestration, shared workflow state, and domain-specific tooling can be combined to produce richer, more grounded business analysis than a single monolithic AI call.

## Features

- 🧭 Multi-agent executive analysis pipeline
- 📊 Objective financial metric extraction from uploaded datasets
- 💬 Local sentiment analysis of customer feedback data
- 🧠 Centralized workflow state shared across all agents
- 🗂️ Reusable in-memory coordination layer for cross-agent context
- 🖥️ Streamlit-based interactive UI
- 📝 Consolidated executive report generation
- 🧾 Full execution logging and error tracking per run

## Architecture

ExecuMind AI is organized into clearly separated layers, each with a single responsibility:

| Component | Responsibility |
|---|---|
| **Streamlit UI** (`app.py`) | Collects the user's business query and renders the final report, execution log, and errors. Contains no business or AI logic. |
| **Orchestrator** | Coordinates the end-to-end pipeline, invoking each agent in sequence and updating the shared `WorkflowState`. |
| **Boardroom** | Central coordination layer that tracks agent completion status, exposes results, and records board-level events. |
| **WorkflowState** | A single source of truth for one execution — holds the user query, every agent's result, metadata, errors, and the execution log. |
| **MemoryManager** | A lightweight, in-memory key-value store for reusable context shared across agents during a single run. Independent from `WorkflowState`. |
| **Specialized Agents** | Executive-focused agents (e.g. Finance, Customer, Market, Operations, Risk, Strategy, Debate, Report) that combine tool output with Gemini reasoning to produce structured analysis. |
| **Gemini Client** | The single integration point with the Google Gemini API, used exclusively by agents for reasoning and report generation. |
| **Tools Layer** | Deterministic, non-AI utilities (e.g. `FinanceTool`, `SentimentTool`) that extract objective facts and statistics from business datasets. |
| **CSVLoader** | The single entry point for reading CSV datasets, used by every tool so dataset loading logic lives in exactly one place. |

This separation keeps data extraction, coordination, and AI reasoning fully decoupled — tools never call Gemini, and the UI never contains business logic.

## Project Structure