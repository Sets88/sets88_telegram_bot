mkdir -p logs
docker stop mcp_fetch_node
docker stop gptchat_bot

docker rm gptchat_bot

docker build -t gptchat_bot .
docker network create tgbot

docker run -d \
    --rm \
    --net tgbot \
    --name mcp_fetch_node \
    tgambet/mcp-fetch-node

docker run -d \
    --net tgbot \
    --userns=host \
    --name gptchat_bot \
    -v $(pwd)/conv:/app/conv \
    -v $(pwd)/uploads:/app/uploads \
    -v $(pwd)/greek_words:/app/greek_words \
    -v $(pwd)/greek_learned:/app/greek_learned \
    -v $(pwd)/greek_stats:/app/greek_stats \
    -v $(pwd)/greek_word_forms:/app/greek_word_forms \
    -v $(pwd)/greek_audio_cache:/app/greek_audio_cache \
    -v $(pwd)/greek_quizzes:/app/greek_quizzes \
    -v $(pwd)/greek_dungeon:/app/greek_dungeon \
    -v $(pwd)/greek_talks:/app/greek_talks \
    -v $(pwd)/webapp/apps:/app/webapp/apps \
    -v $(pwd)/memory:/app/memory \
    -v $(pwd)/user_settings:/app/user_settings \
    -v $(pwd)/config.json:/app/config.json \
    -v $(pwd)/logs:/app/logs \
    -p 8180:8180 \
    gptchat_bot

docker exec -u 0 gptchat_bot chown 1000:1000 /app/memory
docker exec -u 0 gptchat_bot chown 1000:1000 /app/user_settings
docker exec -u 0 gptchat_bot chown 1000:1000 /app/conv
docker exec -u 0 gptchat_bot chown 1000:1000 /app/uploads
docker exec -u 0 gptchat_bot chown -R 1000:1000 /app/logs
docker exec -u 0 gptchat_bot chown 1000:1000 /app/greek_words
docker exec -u 0 gptchat_bot chown 1000:1000 /app/greek_learned
docker exec -u 0 gptchat_bot chown 1000:1000 /app/greek_stats
docker exec -u 0 gptchat_bot chown 1000:1000 /app/greek_word_forms
docker exec -u 0 gptchat_bot chown 1000:1000 /app/greek_audio_cache
docker exec -u 0 gptchat_bot chown 1000:1000 /app/greek_quizzes
docker exec -u 0 gptchat_bot chown 1000:1000 /app/greek_dungeon
docker exec -u 0 gptchat_bot chown 1000:1000 /app/greek_talks
docker exec -u 0 gptchat_bot chown 1000:1000 /app/webapp/apps
