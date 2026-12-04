# Conversational Movie Recommendation Agent

APANPS5560 Applied Generative AI, Final Project

Maggie Teng (mt3952), Olivia Chou (cc5399), Yun-Chien (Athena) Huang (yh3971)

## 1. Problem

Streaming platforms mostly recommend from viewing history, but users often know what they want in words, for example "a mind-bending sci-fi movie, but lighter and under two hours." A traditional recommender cannot read such a request, and a general chatbot may return titles that are not in the catalog, ignore constraints, or repeat movies the user has already seen. We built an agent that turns a natural-language request into recommendations grounded in a real movie catalog, and compared it with two baselines.

## 2. Data

| Dataset | Use |
|---|---|
| MovieLens ml-latest-small (GroupLens) | Ratings for watched-title exclusion, collaborative filtering and the ranking task |
| TMDB API | Overview, genres, keywords, runtime, year and director |
| ReDial (Li et al., 2018, CC BY 4.0) | Natural-language test requests |

MovieLens and TMDB were joined by TMDB ID through `links.csv`. The merge matched 9,621 of 9,742 movies (98.8%). A movie counts as watched if the user rated it.

## 3. System Design

- **Retrieval.** Title, overview, genres and keywords of each movie are embedded with `all-MiniLM-L6-v2` and searched with a FAISS inner-product index.
- **Agent.** A tool-calling loop with `search_movies`, `filter_movies`, `get_movie_details`, `exclude_watched` and `submit_recommendations`, limited to 16 steps. The last two steps only allow submission.
- **Watched titles.** They are removed in code during search, so this does not depend on the model remembering to do it.
- **Validator.** A rule-based check of every pick (in catalog, genres, runtime, year, not watched, not duplicated). Rejected picks get one retry and are otherwise dropped.
- **Serving.** FastAPI `POST /recommend`, packaged with Docker.
- **Model.** `qwen/qwen3-8b` (MLX, 4-bit) running locally in LM Studio through an Anthropic-compatible API. We chose a local model to avoid API cost. The Docker container calls the model server on the host machine.

## 4. Evaluation Setup

**Baselines.** (1) Item-item collaborative filtering using rating history only. (2) The same LLM with no tools.

**Ranking.** For 50 users, the 5 most recent liked movies (rating of 4 or higher) were held out and mixed with 99 unseen movies. Each system ranked the same 104 candidates. We report NDCG@10 and Recall@10. For the LLM systems this is a single call: the "no tools" version sees titles only, and the "agent rank mode" also sees genres and a short overview. Agent rank mode does not use the tool loop.

**Request handling.** We took the seeker's first turns from ReDial test conversations, drafted constraints with keyword rules, sampled 100 requests and evaluated the first 30. Each system returned up to 3 movies. `valid_share` is the share of returned movies that are in the catalog, satisfy the constraints and are unwatched. `fill_rate` is the share of the 3 slots that were filled.

**Ablation.** We removed semantic search (replaced by title keyword matching), personalization, and the validator, one at a time.

## 5. Results

### 5.1 Ranking

| System | NDCG@10 | Recall@10 |
|---|---|---|
| Collaborative filtering | **0.618** | **0.664** |
| LLM, titles only | 0.131 | 0.168 |
| LLM with catalog details (agent rank mode) | 0.080 | 0.108 |
| Random order (simulated) | 0.074 | 0.097 |

Collaborative filtering is far ahead. Both LLM versions are close to random, especially the one with details. Candidates were shuffled, so each quarter of the list should receive about 25% of the picks. The first quarter received 23% of collaborative filtering picks, 41% of titles-only LLM picks and 60% of picks when details were added. This shows a strong position bias on long candidate lists. A possible explanation is that the small model cannot attend evenly to 104 items, and longer descriptions make this worse. We did not test this explanation. We estimate the prompts fit within the 8,192-token context, but did not measure it.

### 5.2 Request Handling and Ablation

| System | valid_share | fill_rate | Valid out of 90 |
|---|---|---|---|
| Collaborative filtering | 0.156 | 1.000 | 14 |
| LLM, no tools | 0.711 | 1.000 | 64 |
| Agent | **1.000** | 0.900 | **81** |
| Agent without semantic search | 1.000 | 0.689 | 62 |
| Agent without personalization | 1.000 | 0.944 | 85 |
| Agent without validator | 1.000 | 0.867 | 78 |

Every movie the agent returned was valid, and it filled 81 of 90 slots with valid movies, compared with 64 for the LLM without tools. The cost is that it sometimes returns fewer than 3 movies. Collaborative filtering scores low because it never reads the request (76 of its picks broke the genre constraint). The no-tool LLM failures were movies already watched (11), genre violations (10) and titles that could not be matched to the catalog (8).

**Semantic search** mattered most: without it, fill rate fell from 0.900 to 0.689.

**The validator** showed no clear effect. Without it, valid share stayed at 1.000, and the difference of 3 filled slots is too small to interpret.

**Personalization** also showed no measurable benefit here: no returned movie was already watched when it was removed. Because request users were paired with MovieLens profiles artificially, overlap between recommendations and watch history is likely to be low.

## 6. Error Analysis

- **Soft preferences are not enforced.** For a request asking for something "lighter", an early run recommended a horror film (Altered States), even after the prompt was changed to avoid horror.
- **Valid but weak matches.** Another run returned My Science Project, a 1985 high school comedy, for a "mind-bending" sci-fi request. It satisfied genre and runtime but not the intent.
- **Recommending the reference title.** For a user who named The Boss Baby as an example of what they like, the agent recommended The Boss Baby itself.

These cases are why a high `valid_share` should not be read as high recommendation quality.

## 7. Limitations

- `valid_share` uses the same rules as the validator and the filter tool, and the agent receives the labelled constraints. This gives the agent a built-in advantage. The no-tool LLM sees only the request text and has no watch history.
- Constraint extraction from free text was therefore not evaluated.
- Test constraints were reviewed by an AI assistant (Claude), not by human annotators. Only explicit genres and decades were encoded.
- ReDial users are not MovieLens users, so request user profiles are simulated.
- Only 30 requests and one small local model were tested.
- The human rating study in our proposal was not carried out, so we make no claim about relevance or explanation quality.

## 8. Conclusion and Future Work

The two tasks favor different methods. For ranking from history, collaborative filtering is clearly better than the small local LLM. For following a natural-language request with explicit constraints, the tool-using agent returned more valid recommendations than either baseline. A natural next step is a hybrid: use collaborative filtering to rank candidates and the agent to understand the request, filter and explain. Other steps are a larger model, ranking in smaller batches, excluding reference titles and unwanted genres, evaluating constraint extraction, and running the human rating study.

## 9. Team Contributions

TODO: the team fills this in to reflect who actually did what.

## Acknowledgements

This product uses the TMDB API but is not endorsed or certified by TMDB. Ratings are from MovieLens (GroupLens). Test requests are from ReDial (Li et al., 2018), CC BY 4.0. AI assistance (Claude) was used to write code, review test constraints and draft this report.
