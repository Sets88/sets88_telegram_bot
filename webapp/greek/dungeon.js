// Labyrinth. The server keeps the run and checks the answers, here is only the picture of it

let dungeon = null;            // The last state from the server
let dungeonBusy = false;
let dungeonDraft = [];         // Chosen tiles of a phrase, their numbers

const ROOM_ART = {
    satyr: '🐐', harpy: '🦅', siren: '🧜‍♀️', cyclops: '👁️', sphinx: '🦁',
    minotaur: '🐂', medusa: '🐍', hydra: '🐉', chest: '🏺', altar: '🔥', merchant: '⚖️'
};
const ROOM_INFO = {
    chest: { name: 'Amphora', trait: 'Gold and something useful' },
    altar: { name: 'Altar', trait: 'Restores 3 hearts' },
    merchant: { name: 'Merchant', trait: 'Sells potions, owls and shields' }
};
const ITEM_INFO = {
    potion: { art: '🍷', name: 'Nectar', text: 'Restores 2 hearts' },
    owl: { art: '🦉', name: 'Owl of Athena', text: 'Gives a hint for one task' },
    shield: { art: '🛡️', name: 'Aegis', text: 'Your next mistake costs nothing' }
};
const ATTACK_INFO = {
    quick: { name: 'Quick strike', text: 'Choose the answer' },
    sound: { name: 'Sound strike', text: 'Listen and write' },
    write: { name: 'Heavy strike', text: 'Write from memory' }
};
const WORD_MARKS = { new: 'A new word', hard: 'A word you get wrong', familiar: 'A familiar word', strong: 'A word you know well' };
const KEYBOARD = ['ςερτυθιοπ', 'ασδφγηξκλ', 'ζχψωβνμ'];
const ACCENTS = { α: 'ά', ε: 'έ', η: 'ή', ι: 'ί', ο: 'ό', υ: 'ύ', ω: 'ώ', ϊ: 'ΐ', ϋ: 'ΰ' };

// ========== State ==========

async function loadDungeon() {
    try {
        dungeon = await apiRequest('dungeon');
    } catch (error) {
        console.error('Error loading the labyrinth:', error);
        dungeon = null;
    }
    renderDungeonCard();
}

async function playDungeon(action, params = {}) {
    if (dungeonBusy) return null;
    dungeonBusy = true;
    const screen = document.getElementById('dungeon-screen');
    screen.classList.add('busy');
    try {
        dungeon = await apiRequest(`dungeon/${action}`, { method: 'POST', body: JSON.stringify(params) });
        return dungeon;
    } catch (error) {
        notify(error.message, { isError: true });
        return null;
    } finally {
        dungeonBusy = false;
        screen.classList.remove('busy');
    }
}

// ========== Entrance ==========

function renderDungeonCard() {
    const card = document.getElementById('dungeon-card');
    card.classList.toggle('hidden', !dungeon);
    if (!dungeon) return;

    const { hero, run } = dungeon;
    const isActive = run && !['won', 'lost'].includes(run.phase);
    card.innerHTML = `
        <span class="dungeon-card-art">${isActive ? ROOM_ART[run.floors.at(-1)[0]] : '🏛️'}</span>
        <span class="dungeon-card-text">
            <b>Labyrinth</b>
            <span>${isActive ? `Continue: floor ${Math.min(run.path.length + 1, run.floors.length)} of ${run.floors.length}` : 'Fight monsters with your words'}</span>
        </span>
        <span class="dungeon-level">Level ${hero.level}</span>
    `;
}

async function openDungeon() {
    if (!dungeon) return;
    showScreen('dungeon-screen');
    renderDungeon();
}

function exitDungeon() {
    stopDungeonSound();
    showMainScreen();
}

async function startDungeon() {
    if (await playDungeon('start')) renderDungeon();
}

async function giveUpDungeon() {
    if (!await confirmAction('Leave this run? Experience stays, gold and items are lost.')) return;
    if (await playDungeon('give-up')) renderDungeon();
}

// ========== Rendering ==========

function renderDungeon() {
    hideDungeonResult();
    if (!isScreenActive('dungeon-screen')) return;
    const { run } = dungeon;
    renderDungeonStatus();
    if (!run) renderDungeonLobby();
    else if (run.phase === 'map') renderDungeonMap();
    else if (run.phase === 'merchant') renderDungeonMerchant();
    else if (run.phase === 'fight') renderDungeonFight();
    else renderDungeonEnd();
    window.scrollTo(0, 0);
}

function setDungeonContent(html) {
    document.getElementById('dungeon-content').innerHTML = html;
}

function renderDungeonStatus() {
    const { run } = dungeon;
    document.getElementById('dungeon-status').innerHTML = run ? `
        <span class="hearts" role="img" aria-label="${run.hp} of ${run.max_hp} hearts">${'<i></i>'.repeat(run.hp)}${'<i class="lost"></i>'.repeat(run.max_hp - run.hp)}</span>
        ${run.is_shielded ? '<span aria-label="Protected">🛡️</span>' : ''}
        <span class="gold">${run.gold} gold</span>
    ` : '<b>Labyrinth</b>';
}

function renderHeroLevel() {
    const { hero } = dungeon;
    return `
        <div class="card">
            <div class="meter-head"><span>Level ${hero.level}</span><span>${hero.xp} / ${hero.next_xp} XP</span></div>
            <div class="progress"><div style="width: ${Math.round(100 * hero.xp / hero.next_xp)}%"></div></div>
        </div>
    `;
}

function renderScene(art, title, text, extra = '') {
    return `
        <div class="scene">
            <div class="scene-art" id="scene-art">${art}</div>
            <div class="scene-title">${title}</div>
            <div class="scene-text">${text}</div>
            ${extra}
        </div>
    `;
}

function renderDungeonLobby() {
    const { hero, words, min_words, due } = dungeon;
    const isReady = words >= min_words;
    setDungeonContent(`
        <div class="stack">
            ${renderScene('🏛️', 'The labyrinth', 'Six floors, a boss at the end. Every monster is made of your words: answer to strike it.')}
            ${renderHeroLevel()}
            <div class="card">
                <b>Trophies</b>
                <div class="trophies">
                    ${hero.trophies.map(x => `
                        <div class="trophy ${x.count ? '' : 'locked'}"><span>${ROOM_ART[x.kind]}</span>${x.name}<small>${x.count ? `beaten ${x.count}×` : 'not beaten'}</small></div>
                    `).join('')}
                </div>
            </div>
            <button class="btn btn-primary btn-wide" onclick="startDungeon()" ${isReady ? '' : 'disabled'}>Enter</button>
            <p class="hint">${isReady
                ? (due ? `${due} ${plural(due, 'word')} to repeat today` : 'About 10 minutes. You can leave and continue later.')
                : `Add at least ${min_words} words to learn, you have ${words}`}</p>
        </div>
    `);
}

function getRoomInfo(room) {
    return dungeon.run.rooms[room] || ROOM_INFO[room];
}

function renderDungeonMap() {
    const { floors, path } = dungeon.run;
    const current = path.length;
    const rooms = floors[current];
    const isBoss = current === floors.length - 1;

    setDungeonContent(`
        <div class="dungeon-map" aria-hidden="true">
            ${floors.map((floor, i) => `
                <div class="map-floor ${i < current ? 'passed' : i === current ? 'current' : ''}">
                    ${floor.map((room, j) => `<span class="${i < current && path[i] !== j ? 'skipped' : ''}">${ROOM_ART[room]}</span>`).join('')}
                </div>
            `).join('')}
        </div>
        <div class="task">
            <div class="task-label">Floor ${current + 1} of ${floors.length}</div>
            <div class="task-word">${isBoss ? 'The boss is here' : 'Choose a door'}</div>
        </div>
        <div class="doors">
            ${rooms.map((room, i) => `
                <button class="door ${isBoss ? 'boss' : ''}" onclick="enterDungeonRoom(${i})">
                    <span class="door-art">${ROOM_ART[room]}</span>
                    <b>${getRoomInfo(room).name}</b>
                    <small>${getRoomInfo(room).trait}</small>
                </button>
            `).join('')}
        </div>
        ${renderDungeonItems(['potion', 'shield'])}
        <button class="btn btn-wide muted" onclick="giveUpDungeon()">Give up the run</button>
    `);
}

function renderDungeonItems(names) {
    const { items, hp, max_hp, is_shielded, turn } = dungeon.run;
    const canUse = {
        potion: hp < max_hp,
        shield: !is_shielded,
        owl: Boolean(turn?.task) && !turn.task.hint
    };
    const owned = names.filter(name => items[name]);
    if (!owned.length) return '';
    return `<div class="items">${owned.map(name => `
        <button class="item" onclick="useDungeonItem('${name}')" ${canUse[name] ? '' : 'disabled'} aria-label="${ITEM_INFO[name].name}: ${ITEM_INFO[name].text}">
            <span>${ITEM_INFO[name].art}</span>${ITEM_INFO[name].name}${items[name] > 1 ? ` ×${items[name]}` : ''}
        </button>
    `).join('')}</div>`;
}

function renderDungeonMerchant() {
    const { prices, items, gold } = dungeon.run;
    setDungeonContent(`
        <div class="stack">
            ${renderScene(ROOM_ART.merchant, 'Merchant', `You have ${gold} gold`)}
            <div class="rows">
                ${Object.keys(prices).map(name => `
                    <div class="row shop-row">
                        <span class="shop-art">${ITEM_INFO[name].art}</span>
                        <div class="row-main"><b>${ITEM_INFO[name].name}</b><div class="row-meta">${ITEM_INFO[name].text}. You have ${items[name]}</div></div>
                        <button class="btn btn-soft" onclick="buyDungeonItem('${name}')" ${gold < prices[name] ? 'disabled' : ''}>${prices[name]} gold</button>
                    </div>
                `).join('')}
            </div>
            <button class="btn btn-primary btn-wide" onclick="leaveDungeonMerchant()">Go on</button>
        </div>
    `);
}

function renderMonster() {
    const { monster } = dungeon.run;
    const share = Math.round(100 * Math.max(0, monster.hp) / monster.max_hp);
    return `
        <div class="scene scene-fight">
            <div class="scene-art" id="scene-art">${ROOM_ART[monster.kind]}</div>
            <div class="scene-side">
                <div class="scene-title">${monster.rage ? 'Angry ' : ''}${monster.name}</div>
                <div class="monster-hp"><div id="monster-hp" style="width: ${share}%"></div></div>
                <div class="scene-text"><span id="monster-hp-text">${Math.max(0, monster.hp)} / ${monster.max_hp}</span> · ${monster.trait}</div>
            </div>
        </div>
    `;
}

function renderDungeonFight() {
    const { turn } = dungeon.run;
    dungeonDraft = [];
    const body = turn.task ? renderDungeonTask(turn) : `
        <div class="task">
            <div class="task-label">${turn.kind === 'form' ? 'Form of a word' : WORD_MARKS[turn.mark]}</div>
            <div class="task-word">Choose a strike</div>
        </div>
        <div class="attacks">
            ${turn.attacks.map(({ name, damage }) => `
                <button class="attack" onclick="chooseDungeonAttack('${name}')">
                    <span><b>${ATTACK_INFO[name].name}</b><small>${ATTACK_INFO[name].text}</small></span>
                    <span class="damage">−${damage}</span>
                </button>
            `).join('')}
        </div>
    `;
    setDungeonContent(renderMonster() + body + renderDungeonItems(turn.task ? ['owl', 'potion', 'shield'] : ['potion', 'shield']));

    const input = document.getElementById('dungeon-input');
    if (input) {
        input.addEventListener('keydown', e => {
            if (e.key === 'Enter' && !e.isComposing) submitDungeonSpelling();
        });
        input.focus({ preventScroll: true });
    }
    if (turn.task?.type === 'phrase') renderDungeonPhrase();
    if (turn.task?.type === 'sound') playDungeonSound();
}

function renderDungeonTask({ kind, task }) {
    const promptClass = task.prompt_language === 'greek' ? 'greek' : '';
    const label = {
        quick: task.options_language === 'greek' ? 'Choose the Greek word' : 'What does it mean?',
        write: 'Write it in Greek',
        sound: 'Listen and write',
        phrase: 'Put the phrase together'
    }[task.type];
    const head = `
        <div class="task">
            <div class="task-label">${kind === 'form' ? escapeHtml(translateFormLabel(task.label)) : label}</div>
            <div class="task-word ${promptClass}">${escapeHtml(task.prompt)}</div>
            ${task.note ? `<div class="task-label">${escapeHtml(task.note)}</div>` : ''}
        </div>
    `;

    if (task.type === 'quick') {
        return head + `<div class="options">${task.options.map((option, i) => `
            <button class="option-btn ${task.options_language === 'greek' ? 'greek' : ''}" onclick="answerDungeonOption(${i})" ${task.hint?.includes(i) ? 'disabled' : ''}>${escapeHtml(option)}</button>
        `).join('')}</div>`;
    }

    const hint = task.hint ? `<p class="owl-hint">🦉 <span class="greek">${escapeHtml(task.hint)}</span></p>` : '';
    if (task.type === 'phrase') {
        return head + hint + `
            <div id="phrase-answer" class="phrase-answer"></div>
            <div id="phrase-tiles" class="phrase-tiles"></div>
            <button id="phrase-submit" class="btn btn-primary btn-wide" onclick="submitDungeonPhrase()">Strike</button>
        `;
    }
    return head + (task.type === 'sound' ? `
        <div class="btn-row sound-row">
            <button id="dungeon-sound" class="btn btn-soft" onclick="playDungeonSound()">${icon('sound')}Listen again</button>
            <button class="btn btn-soft" onclick="muteDungeon()">Can’t listen</button>
        </div>
    ` : '') + hint + `
        <input id="dungeon-input" class="input greek" inputmode="none" lang="el" autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false"
            placeholder="${task.length} ${plural(task.length, 'letter')}" aria-label="Your answer">
        <div class="keyboard">
            ${KEYBOARD.map((row, i) => `<div>${[...row].map(x => `<button data-key="${x}">${x}</button>`).join('')}${i === 2
                ? '<button data-key="accent" aria-label="Accent">΄</button><button data-key="back" aria-label="Delete">⌫</button>' : ''}</div>`).join('')}
            <div><button data-key=" " class="key-space" aria-label="Space">space</button><button data-key="enter" class="key-enter">Strike</button></div>
        </div>
    `;
}

// ========== Moves ==========

async function enterDungeonRoom(index) {
    if (dungeonBusy) return;
    const { run } = dungeon;
    const room = run.floors[run.path.length][index];
    // Tasks of these rooms are made by LLM and may be not ready yet
    if (room === 'sphinx' || run.path.length === run.floors.length - 1) {
        setDungeonContent(`<div class="screen-center"><div class="loader"></div><p class="muted">${getRoomInfo(room).name} is waking up…</p></div>`);
    }
    const data = await playDungeon('enter', { floor: run.path.length, room: index });
    if (!data) {
        await loadDungeon();
        if (dungeon) renderDungeon();
        return;
    }
    renderDungeon();
    const { reward } = data;
    if (!reward || !isScreenActive('dungeon-screen')) return;
    showDungeonResult(
        true,
        room === 'chest' ? `${reward.gold} gold and ${ITEM_INFO[reward.item].name}` : reward.hp ? `+${reward.hp} ${plural(reward.hp, 'heart')}` : 'You are healthy',
        room === 'chest' ? ITEM_INFO[reward.item].text : 'The fire of the altar warms you'
    );
}

async function chooseDungeonAttack(attack) {
    if (await playDungeon('attack', { attack })) renderDungeon();
}

async function useDungeonItem(item) {
    const draft = document.getElementById('dungeon-input')?.value;
    const tiles = dungeonDraft;
    if (!await playDungeon('use', { item })) return;
    renderDungeon();
    // An unfinished answer must survive it
    const input = document.getElementById('dungeon-input');
    if (input && draft) input.value = draft;
    if (dungeon.run.turn?.task?.type === 'phrase') {
        dungeonDraft = tiles;
        renderDungeonPhrase();
    }
}

async function buyDungeonItem(item) {
    if (await playDungeon('buy', { item })) renderDungeon();
}

async function leaveDungeonMerchant() {
    if (await playDungeon('leave')) renderDungeon();
}

async function muteDungeon() {
    stopDungeonSound();
    if (await playDungeon('mute')) renderDungeon();
}

function answerDungeonOption(index) {
    const { task } = dungeon.run.turn;
    sendDungeonAnswer(task.options[index], (result) => {
        document.querySelectorAll('#dungeon-content .option-btn').forEach((button, i) => {
            button.disabled = true;
            if (task.options[i] === result.answer) button.classList.add('correct');
            else if (i === index) button.classList.add('incorrect');
        });
    });
}

function submitDungeonSpelling() {
    const input = document.getElementById('dungeon-input');
    if (!input || !input.value.trim()) return;
    sendDungeonAnswer(input.value, () => {
        input.disabled = true;
        document.querySelector('.keyboard').classList.add('hidden');
    });
}

function submitDungeonPhrase() {
    const { tiles } = dungeon.run.turn.task;
    if (dungeonDraft.length !== tiles.length) return;
    sendDungeonAnswer(dungeonDraft.map(i => tiles[i]).join(' '), () => {
        document.getElementById('phrase-submit').classList.add('hidden');
        document.querySelectorAll('#phrase-answer button').forEach(button => { button.disabled = true; });
    });
}

function renderDungeonPhrase() {
    const { tiles } = dungeon.run.turn.task;
    const tile = (i, isUsed) => `<button class="tile greek" data-tile="${i}" ${isUsed ? 'disabled' : ''}>${escapeHtml(tiles[i])}</button>`;
    document.getElementById('phrase-answer').innerHTML = dungeonDraft.map(i => tile(i, false)).join('');
    document.getElementById('phrase-tiles').innerHTML = tiles.map((_, i) => tile(i, dungeonDraft.includes(i))).join('');
    document.getElementById('phrase-submit').disabled = dungeonDraft.length !== tiles.length;
}

function pressDungeonKey(key) {
    const input = document.getElementById('dungeon-input');
    if (!input || input.disabled) return;
    if (key === 'enter') return submitDungeonSpelling();

    let start = input.selectionStart;
    const end = input.selectionEnd;
    let text = key;
    if (key === 'back') {
        if (start === end) start = Math.max(0, start - 1);
        text = '';
    } else if (key === 'accent') {
        // The accent is put on the letter before the cursor, pressing again removes it
        const letter = input.value[start - 1];
        const plain = Object.keys(ACCENTS).find(x => ACCENTS[x] === letter);
        if (start !== end || !(ACCENTS[letter] || plain)) return;
        text = ACCENTS[letter] || plain;
        start--;
    }
    input.setRangeText(text, start, end, 'end');
    input.focus({ preventScroll: true });
}

async function sendDungeonAnswer(answer, showAnswer) {
    const before = dungeon.run;
    const data = await playDungeon('answer', { task_id: before.turn.task.id, answer });
    if (!data) {
        await loadDungeon();
        if (dungeon) renderDungeon();
        return;
    }
    stopDungeonSound();
    if (!isScreenActive('dungeon-screen')) return;
    const { result, run } = data;
    if (!result) return renderDungeon();  // The word was deleted in the meantime

    showAnswer(result);
    document.querySelector('#dungeon-content .items')?.classList.add('hidden');
    renderDungeonStatus();
    const isGood = result.check !== 'wrong';
    const hp = Math.max(0, run.monster.hp);
    document.getElementById('monster-hp').style.width = `${Math.round(100 * hp / run.monster.max_hp)}%`;
    document.getElementById('monster-hp-text').textContent = `${hp} / ${run.monster.max_hp}`;
    document.getElementById('scene-art').classList.add(hp === 0 ? 'dead' : isGood ? 'hit' : 'bite');
    tg?.HapticFeedback?.notificationOccurred(isGood ? 'success' : 'error');

    const verdict = isGood
        ? (hp === 0 ? `${run.monster.name} is defeated` : `Hit! −${result.damage}`)
        : result.is_blocked ? 'The shield saved you' : `Mistake: −${result.hearts} ${plural(result.hearts, 'heart')}`;
    const note = {
        accent: 'Mind the accent',
        typo: 'Almost: one letter is wrong, so the hit is weaker',
        synonym: 'Your word is right too, but another one was meant'
    }[result.check];
    const gains = [
        result.xp && `+${result.xp} XP`,
        result.gold && `+${result.gold} gold`,
        result.stolen && `−${result.stolen} gold`,
        result.is_level_up && `<b>Level ${data.hero.level}!</b>`
    ].filter(Boolean).join(' · ');
    showDungeonResult(isGood, verdict, `
        ${note ? `<div class="status-warn">${note}</div>` : ''}
        <div class="result-answer">
            <span class="greek">${escapeHtml(result.translation || before.turn.kind === 'form' ? result.answer : result.greek)}</span>
            ${speakButton(result.translation || before.turn.kind === 'form' ? result.answer : result.greek, 'greek')}
        </div>
        <div>${escapeHtml(result.translation || (before.turn.kind === 'form' ? `${result.greek} — ${result.russian}` : result.russian))}</div>
        <div class="muted">${gains}</div>
    `, before.turn.kind === 'word' ? result.word_id : null);
}

// ========== Result ==========

function showDungeonResult(isGood, verdict, html, wordId = null) {
    const panel = document.getElementById('dungeon-result');
    panel.firstElementChild.innerHTML = `
        <div class="verdict ${isGood ? 'good' : 'bad'}">${verdict}</div>
        <div class="result-text">${html}</div>
        <div class="btn-row">
            ${wordId ? `<button class="btn btn-soft" onclick="learnDungeonWord(${jsArg(wordId)}, this)">I know it</button>` : ''}
            <button id="dungeon-next" class="btn btn-primary" onclick="renderDungeon()">Next</button>
        </div>
    `;
    panel.classList.remove('hidden');
    // Enter goes on
    document.getElementById('dungeon-next').focus({ preventScroll: true });
}

function hideDungeonResult() {
    document.getElementById('dungeon-result').classList.add('hidden');
}

// The word leaves the game, the current turn may be about it
async function learnDungeonWord(wordId, button) {
    setBusy(button, true);
    await markWordAsLearned(wordId);
    await loadDungeon();
    if (dungeon) renderDungeon();
    else exitDungeon();
}

function renderDungeonEnd() {
    const { run } = dungeon;
    const isWon = run.phase === 'won';
    const { correct, mistakes, xp } = run.stats;
    setDungeonContent(`
        <div class="stack">
            ${renderScene(
                isWon ? '🏆' : '💀',
                isWon ? `${run.monster.name} is defeated` : 'The labyrinth won this time',
                isWon ? 'You found the way out' : `${run.monster.name} stopped you on floor ${run.path.length}`
            )}
            <div class="tiles">
                <div class="card"><div class="tile-value">${correct}</div><div class="muted">correct answers</div></div>
                <div class="card"><div class="tile-value">+${xp}</div><div class="muted">experience</div></div>
            </div>
            ${renderHeroLevel()}
            ${mistakes.length ? `
                <div class="card"><b>Words to look at again</b>
                    <div class="mistakes greek">${mistakes.map(escapeHtml).join(', ')}</div>
                </div>` : ''}
            <button class="btn btn-primary btn-wide" onclick="startDungeon()">New run</button>
            <button class="btn btn-soft btn-wide" onclick="exitDungeon()">Back to words</button>
        </div>
    `);
}

// ========== Sound ==========

let dungeonAudio = null;  // {task, url, player}

function stopDungeonSound() {
    dungeonAudio?.player.pause();
}

async function playDungeonSound() {
    const taskId = dungeon.run.turn.task.id;
    const button = document.getElementById('dungeon-sound');
    try {
        if (dungeonAudio?.task !== taskId) {
            button.classList.add('busy');
            const response = await fetch('/greek/api/dungeon/audio', { headers: { 'X-Telegram-Init-Data': tg?.initData || '' } });
            if (!response.ok) throw new Error(`HTTP error ${response.status}`);
            const isFile = response.headers.get('Content-Type')?.includes('audio/');
            const url = isFile ? URL.createObjectURL(await response.blob()) : (await response.json()).audio_url;
            if (dungeon?.run?.turn?.task?.id !== taskId || !isScreenActive('dungeon-screen')) return;
            if (dungeonAudio) URL.revokeObjectURL(dungeonAudio.url);
            dungeonAudio = { task: taskId, url, player: new Audio(url) };
        }
        dungeonAudio.player.currentTime = 0;
        await dungeonAudio.player.play();
    } catch (error) {
        console.error('Error playing the dictation:', error);
        // Browsers may forbid a sound without a tap, "Listen again" works then
        if (error.name !== 'NotAllowedError' && error.name !== 'AbortError') {
            notify('Couldn’t play the audio. Tap “Can’t listen” to write by the meaning.', { isError: true });
        }
    } finally {
        button?.classList.remove('busy');
    }
}

document.addEventListener('DOMContentLoaded', () => {
    const content = document.getElementById('dungeon-content');
    // The input must keep the focus while the keys are pressed
    content.addEventListener('pointerdown', (e) => {
        if (e.target.closest('.keyboard')) e.preventDefault();
    });
    content.addEventListener('click', (e) => {
        const key = e.target.closest('[data-key]');
        if (key) return pressDungeonKey(key.dataset.key);

        const tile = e.target.closest('[data-tile]');
        if (!tile || dungeonBusy) return;
        const number = Number(tile.dataset.tile);
        dungeonDraft = dungeonDraft.includes(number) ? dungeonDraft.filter(x => x !== number) : [...dungeonDraft, number];
        renderDungeonPhrase();
    });
});
