// Greek Learning Web App - Main Application Logic

// Initialize Telegram WebApp SDK
const tg = window.Telegram?.WebApp;

// App State
const state = {
    learningWords: [],
    learnedWords: [],
    stats: {},
    level: 'A2',  // Language level, words and sentences are generated for it
    // Language Greek is learned from. Translations are called "russian" in the API, whatever language they are in
    language: 'ru',
    languages: { ru: 'Russian' },  // Code -> name

    wordsView: 'learning',  // or 'learned'
    wordsQuery: '',
    wordsTypeFilter: '',
    wordsShown: 60,

    // Training
    exerciseType: null,      // 'sentence', 'matching' or 'anki'
    exerciseSession: 0,      // Changes with every exercise, answers of the server for the old ones are ignored
    currentExercise: null,
    exerciseCount: 0,
    selectedWordType: '',    // '' = all, 'noun', 'verb', 'adjective'
    sentenceTopic: '',       // '' = any
    fetchWordsTopic: '',
    selectedListForPractice: null,
    matchingState: {},
    ankiState: {},

    lists: [],               // All unique list names
    currentList: null,       // Opened list
    renamedList: null,
    detailsRequest: 0,       // The same as exerciseSession, but for the sheet of a word

    quizzes: [],
    quizPollTimer: null,
    quizSession: null  // {quizId, title, questions, index, correct, answered}
};

// Must match MAX_SOURCE_CHARS in lib/quiz.py
const QUIZ_MAX_SOURCE_CHARS = 150000;
const QUIZ_POLL_INTERVAL_MS = 3000;

// ========== API Helper Functions ==========

async function apiRequest(endpoint, options = {}) {
    const url = `/greek/api/${endpoint}`;

    try {
        const response = await fetch(url, {
            ...options,
            headers: {
                'Content-Type': 'application/json',
                'X-Telegram-Init-Data': tg?.initData || '',
                ...options.headers
            }
        });

        if (!response.ok) {
            let errorMsg = 'API request failed';
            try {
                const error = await response.json();
                errorMsg = error.error || errorMsg;
            } catch (e) {
                errorMsg = `${response.status} ${response.statusText}`;
            }
            throw new Error(errorMsg);
        }

        return await response.json();
    } catch (error) {
        console.error('API Request failed:', error);
        throw error;
    }
}

async function loadWords() {
    try {
        const data = await apiRequest('words');
        state.learningWords = (data.words || []).sort(compareWords);
    } catch (error) {
        console.error('Error loading words:', error);
        notify('Couldn’t load words', { isError: true });
    }
    renderWords();
}

async function loadLearnedWords() {
    try {
        const data = await apiRequest('learned');
        state.learnedWords = (data.words || []).sort(compareWords);
    } catch (error) {
        console.error('Error loading learned words:', error);
        notify('Couldn’t load learned words', { isError: true });
    }
    renderWords();
}

async function loadStats() {
    try {
        state.stats = await apiRequest('stats');
    } catch (error) {
        console.error('Error loading stats:', error);
        notify('Couldn’t load statistics', { isError: true });
    }
    renderStats();
    renderHero();
}

function renderLevel(isSaving = false) {
    const select = document.getElementById('level-select');
    select.value = state.level;
    select.disabled = isSaving;
    document.getElementById('level-value').textContent = state.level;
    document.getElementById('fetch-level').textContent = state.level;
}

function getLanguageName() {
    return state.languages[state.language] || state.language;
}

function renderLanguage(isSaving = false) {
    const select = document.getElementById('language-select');
    select.innerHTML = Object.entries(state.languages)
        .sort((a, b) => a[1].localeCompare(b[1]))
        .map(([code, name]) => `<option value="${escapeHtml(code)}">${escapeHtml(name)}</option>`).join('');
    select.value = state.language;
    select.disabled = isSaving;

    const name = getLanguageName();
    document.getElementById('language-value').textContent = state.language.toUpperCase();
    document.querySelectorAll('.language-name').forEach(el => { el.textContent = name; });
    document.getElementById('words-search-input').placeholder = `Search in Greek or ${name}`;
}

async function loadSettings() {
    const data = await apiRequest('settings');
    state.level = data.level;
    state.language = data.language;
    state.languages = data.languages;
    renderLevel();
    renderLanguage();
}

async function saveLanguage(language) {
    const previousName = getLanguageName();
    document.getElementById('language-select').disabled = true;

    try {
        await apiRequest('settings', {
            method: 'POST',
            body: JSON.stringify({ language })
        });
    } catch (error) {
        console.error('Error saving language:', error);
        renderLanguage();
        notify('Couldn’t change the language', { isError: true });
        return;
    }

    // Every language has its own words, the old ones must not stay on the screen even if loading fails
    state.language = language;
    state.learningWords = [];
    state.learnedWords = [];
    state.stats = {};
    dungeon = null;
    talkData = null;
    renderLanguage(true);
    renderWords(true);
    notify(`Now learning from ${getLanguageName()}. Your ${previousName} words are kept separately.`);
    await Promise.all([loadWords(), loadLearnedWords(), loadStats(), loadDungeon(), loadTalk()]);
    renderLanguage();
}

async function saveLevel(level) {
    const previousLevel = state.level;
    state.level = level;
    renderLevel(true);

    try {
        await apiRequest('settings', {
            method: 'POST',
            body: JSON.stringify({ level })
        });
        notify(`New words and sentences will be level ${level}`);
    } catch (error) {
        console.error('Error saving level:', error);
        state.level = previousLevel;
        notify('Couldn’t save the level', { isError: true });
    }
    renderLevel();
}

async function addCustomWord(wordText) {
    const errorEl = document.getElementById('add-word-error');
    const button = document.getElementById('add-custom-word-confirm-btn');
    if (button.classList.contains('busy')) return;

    errorEl.classList.add('hidden');
    setBusy(button, true);
    try {
        const data = await apiRequest('add-word', {
            method: 'POST',
            body: JSON.stringify({ word: wordText, language: 'auto' })
        });
        closeModal('add-custom-word-modal');
        notify(`Added: ${data.word.greek} — ${data.word.russian}`);
        await loadWords();
    } catch (error) {
        console.error('Error adding custom word:', error);
        errorEl.textContent = error.message || 'Couldn’t add the word';
        errorEl.classList.remove('hidden');
    } finally {
        setBusy(button, false);
    }
}

async function fetchNewWords(count) {
    const button = document.getElementById('fetch-confirm-btn');
    if (button.classList.contains('busy')) return;

    setBusy(button, true);
    try {
        const data = await apiRequest('fetch-words', {
            method: 'POST',
            body: JSON.stringify({ count, topic: state.fetchWordsTopic })
        });
        const added = data.new_words?.length || 0;
        closeModal('fetch-words-modal');
        notify(`Added: ${added} ${plural(added, 'word')}`);
        await loadWords();
    } catch (error) {
        console.error('Error fetching words:', error);
        notify('Couldn’t find words, please try again', { isError: true });
    } finally {
        setBusy(button, false);
    }
}


function getVerbFormPreferences() {
    const tenseCheckboxes = document.querySelectorAll('input[name="tense"]:checked');
    const personCheckboxes = document.querySelectorAll('input[name="person"]:checked');

    const tenses = Array.from(tenseCheckboxes).map(cb => cb.value);
    const persons = Array.from(personCheckboxes).map(cb => cb.value);

    // Default to all if none selected
    return {
        tenses: tenses.length > 0 ? tenses : ['present', 'past', 'future', 'other'],
        persons: persons.length > 0 ? persons : ['1st', '2nd', '3rd', 'mixed']
    };
}

function getCardVerbFormPreferences() {
    const getChecked = name => Array.from(document.querySelectorAll(`input[name="${name}"]:checked`)).map(cb => cb.value);
    return { tenses: getChecked('card-tense'), persons: getChecked('card-person') };
}


function filterFormsByPreferences(forms, prefs) {
    const { tenses, persons } = prefs;
    const hasTense = tenses.length > 0;
    const hasPerson = persons.length > 0;

    const tenseMatches = (label) => {
        if (!hasTense) return true;
        const l = label.toLowerCase();
        return tenses.some(t => {
            if (t === 'present')    return l.includes('present') && !l.includes('lemma');
            if (t === 'past')       return l.includes('aorist') || (l.includes('past') && !l.includes('lemma'));
            if (t === 'future')     return l.includes('future');
            if (t === 'imperative') return l.includes('imperative');
            return false;
        });
    };

    const personMatches = (label) => {
        if (!hasPerson) return true;
        const l = label.toLowerCase();
        return persons.some(p => {
            if (p === 'mixed') return true;
            if (p === '1st')   return l.includes('εγώ') || l.includes('εμείς');
            if (p === '2nd')   return l.includes('εσύ') || l.includes('εσείς');
            if (p === '3rd')   return l.includes('αυτός') || l.includes('αυτοί') || l.includes('αυτή') || l.includes('αυτές') || l.includes('αυτό');
            return false;
        });
    };

    const matching = forms.filter(f => {
        const label = f.label || '';
        return tenseMatches(label) && personMatches(label);
    });

    if (matching.length === 0) return null;
    return matching[Math.floor(Math.random() * matching.length)];
}

// Forms are made by the AI if they are not in the cache, so there are never many requests at once
const MAX_FORM_REQUESTS = 3;
const formRequests = { active: 0, waiting: [] };

async function limitFormRequests(job) {
    // A finished request passes its place to the next one
    if (formRequests.active >= MAX_FORM_REQUESTS) await new Promise(resolve => formRequests.waiting.push(resolve));
    else formRequests.active++;
    try {
        return await job();
    } finally {
        const next = formRequests.waiting.shift();
        if (next) next();
        else formRequests.active--;
    }
}

async function resolveWordFormForExercise(word, prefs, session) {
    // Returns {greek, russian} for the word: specific form if prefs set, base form otherwise.
    // Endpoint does cache-first + AI fallback internally.
    const noPrefs = prefs.tenses.length === 0 && prefs.persons.length === 0;
    if (noPrefs || word.word_type !== 'verb') {
        return { greek: word.greek, russian: word.russian };
    }
    try {
        const data = await limitFormRequests(() => (
            // The exercise could be closed while the request was waiting
            session === state.exerciseSession ? apiRequest(`word-forms-cached/${word.id}`) : {}
        ));
        const forms = data.forms || [];
        if (forms.length === 0) return { greek: word.greek, russian: word.russian };
        const picked = filterFormsByPreferences(forms, prefs);
        if (!picked) return { greek: word.greek, russian: word.russian };
        return { greek: picked.greek, russian: picked.russian };
    } catch (e) {
        console.warn(`Could not fetch forms for word ${word.id}, using base form`, e);
        return { greek: word.greek, russian: word.russian };
    }
}

async function deleteWord(wordId) {
    const word = findWord(wordId);
    if (!word || !await confirmAction(`Delete the word “${word.greek}”?`)) return;

    try {
        await apiRequest(`words/${wordId}`, { method: 'DELETE' });
        closeModal('word-details-modal');
        notify('Word deleted');
        await loadWords();
    } catch (error) {
        console.error('Error deleting word:', error);
        notify('Couldn’t delete the word', { isError: true });
    }
}

async function markWordAsLearned(wordId) {
    const word = findWord(wordId);
    try {
        await apiRequest('mark-learned', {
            method: 'POST',
            body: JSON.stringify({ word_id: wordId })
        });
        closeModal('word-details-modal');
        notify(`“${word?.greek || 'Word'}” learned`, { action: 'Undo', onAction: () => moveToLearning(wordId) });
        await Promise.all([loadWords(), loadLearnedWords()]);
    } catch (error) {
        console.error('Error marking as learned:', error);
        notify('Couldn’t mark the word as learned', { isError: true });
    }
}

async function moveToLearning(wordId) {
    try {
        await apiRequest('move-to-learning', {
            method: 'POST',
            body: JSON.stringify({ word_id: wordId })
        });
        closeModal('word-details-modal');
        notify('The word is back in learning');
        await Promise.all([loadWords(), loadLearnedWords()]);
    } catch (error) {
        console.error('Error moving to learning:', error);
        notify('Couldn’t move the word back', { isError: true });
    }
}

async function editWord(wordId, updates) {
    try {
        const data = await apiRequest(`words/${wordId}`, {
            method: 'PATCH',
            body: JSON.stringify(updates)
        });
        return data;
    } catch (error) {
        console.error('Error editing word:', error);
        throw error;
    }
}

async function getExercise() {
    const session = showExerciseLoading();
    try {
        let wordId = null;
        if (state.selectedListForPractice) {
            const words = getPracticeWords();
            if (words.length === 0) {
                throw new Error('No learning words in this list');
            }
            wordId = words[Math.floor(Math.random() * words.length)].id;
        }

        const params = new URLSearchParams({ direction: 'random' });
        if (wordId) params.set('word_id', wordId);

        if (state.selectedWordType) {
            params.set('word_type', state.selectedWordType);
            if (state.selectedWordType === 'verb') {
                const prefs = getVerbFormPreferences();
                params.set('verb_tenses', prefs.tenses.join(','));
                params.set('verb_persons', prefs.persons.join(','));
            }
        }
        if (state.sentenceTopic) params.set('topic', state.sentenceTopic);

        const data = await apiRequest(`exercise?${params}`);
        if (session !== state.exerciseSession) return;

        state.currentExercise = data;
        state.exerciseCount++;
        renderExercise();
    } catch (error) {
        console.error('Error getting exercise:', error);
        if (session !== state.exerciseSession) return;
        showMainScreen();
        notify('Couldn’t create an exercise', { isError: true });
    }
}

async function validateAnswer(userAnswer) {
    try {
        const data = await apiRequest('validate', {
            method: 'POST',
            body: JSON.stringify({
                word_id: state.currentExercise.word_id,
                user_answer: userAnswer,
                correct_answer: state.currentExercise.correct_answer,
                direction: state.currentExercise.direction
            })
        });

        return data;
    } catch (error) {
        console.error('Error validating answer:', error);
        throw error;
    }
}

async function getMatchingExercise() {
    const direction = 'greek_to_russian';
    const session = showExerciseLoading();
    try {
        let data;

        // Pairs of a list are made of its words, the server picks from all words
        if (state.selectedListForPractice) {
            const words = [...getPracticeWords()].sort(() => Math.random() - 0.5);
            if (words.length === 0) {
                throw new Error('No learning words in this list');
            }
            const selected = Array.from({ length: 10 }, (_, i) => words[i % words.length]);
            data = {
                exercise_type: 'matching_cards',
                direction,
                pairs: selected.map(w => ({ word_id: w.id, greek: w.greek, russian: w.russian }))
            };
        } else {
            const params = new URLSearchParams({ direction });
            if (state.selectedWordType) params.set('word_type', state.selectedWordType);
            data = await apiRequest(`exercise/matching?${params}`);
        }

        // Resolve verb forms (cache-first, AI fallback via endpoint)
        const prefs = getCardVerbFormPreferences();
        if (prefs.tenses.length > 0 || prefs.persons.length > 0) {
            data.pairs = await Promise.all(data.pairs.map(async pair => {
                const word = findWord(pair.word_id);
                return word ? { ...pair, ...await resolveWordFormForExercise(word, prefs, session) } : pair;
            }));
        }
        if (session !== state.exerciseSession) return;

        state.currentExercise = data;
        state.matchingState = { selectedLeft: null, selectedRight: null, matchedPairs: [], incorrectAttempts: 0, locked: false };
        renderMatchingExercise();
    } catch (error) {
        console.error('Error getting matching exercise:', error);
        if (session !== state.exerciseSession) return;
        showMainScreen();
        notify('Couldn’t create an exercise', { isError: true });
    }
}

// ========== Anki Cards Exercise ==========

// Forms of these next cards are prepared while the current one is being answered
const ANKI_FORMS_AHEAD = 3;

function isWordDue(word) {
    return !word.srs_next_review || new Date(word.srs_next_review) <= new Date();
}

// The words which will be due first
function buildEarlyAnkiDeck(words, limitValue) {
    const deck = words.filter(w => !isWordDue(w)).sort((a, b) => new Date(a.srs_next_review) - new Date(b.srs_next_review));
    return limitValue === 'all' ? deck : deck.slice(0, parseInt(limitValue));
}

// New words and the ones it is time to repeat
function buildAnkiDeck(allWords, limitValue) {
    const words = allWords.filter(isWordDue);
    const shuffle = arr => [...arr].sort(() => Math.random() - 0.5);

    const isHard = w => !w.srs_next_review || w.srs_repetitions === 0;
    const hard   = shuffle(words.filter(isHard));
    const normal = shuffle(words.filter(w => !isHard(w) && w.srs_repetitions <= 3));
    const easy   = shuffle(words.filter(w => !isHard(w) && w.srs_repetitions >= 4));

    if (limitValue === 'all') {
        return [...hard, ...normal, ...easy];
    }

    const total = parseInt(limitValue);
    const pick = (arr, n) => arr.slice(0, Math.min(n, arr.length));

    const nHard   = Math.round(total * 0.6);
    const nNormal = Math.round(total * 0.3);
    const nEasy   = total - nHard - nNormal;

    const pickedHard   = pick(hard,   nHard);
    const pickedNormal = pick(normal, nNormal);
    const pickedEasy   = pick(easy,   nEasy);

    const deficit = (nHard - pickedHard.length)
                  + (nNormal - pickedNormal.length)
                  + (nEasy - pickedEasy.length);

    const extraHard   = pick(hard.slice(pickedHard.length),     deficit);
    const extraNormal = pick(normal.slice(pickedNormal.length), deficit - extraHard.length);
    const extraEasy   = pick(easy.slice(pickedEasy.length),     deficit - extraHard.length - extraNormal.length);

    return shuffle([...pickedHard, ...pickedNormal, ...pickedEasy,
                    ...extraHard, ...extraNormal, ...extraEasy]);
}

// isEarly: practice before the time, it doesn't change the schedule
function startAnkiExercise(isEarly = false) {
    const limit = document.querySelector('input[name="anki-limit"]:checked').value;
    const words = getPracticeWords();
    const deck = isEarly ? buildEarlyAnkiDeck(words, limit) : buildAnkiDeck(words, limit);
    const session = showExerciseLoading();
    if (deck.length === 0) {
        renderAnkiEnd('Nothing to repeat now');
        return;
    }
    state.ankiState = {
        words: deck.map(word => ({ ...word })), currentIndex: 0, isEarly, session, prefs: getCardVerbFormPreferences()
    };
    showAnkiCard();
}

async function showAnkiCard() {
    const { words, currentIndex, prefs, session } = state.ankiState;
    state.ankiState.greekRevealed = state.ankiState.russianRevealed = false;

    const loads = words.slice(currentIndex, currentIndex + ANKI_FORMS_AHEAD + 1).map(word => {
        word.formRequest ||= resolveWordFormForExercise(word, prefs, session).then(form => {
            word.displayGreek = form.greek;
            word.displayRussian = form.russian;
        });
        return word.formRequest;
    });
    if (!words[currentIndex].displayGreek) showExerciseView('exercise-loading');
    await loads[0];
    if (session !== state.exerciseSession) return;
    renderAnkiCard();
}

function renderAnkiEnd(title) {
    const words = getPracticeWords();
    const due = words.filter(isWordDue).length;
    const later = words.length - due;
    const next = Math.min(...words.filter(w => !isWordDue(w)).map(w => new Date(w.srs_next_review)));

    showExerciseView('anki-view');
    setSessionProgress('exercise', '');
    document.getElementById('anki-view').innerHTML = `
        <div class="empty-state">
            <svg class="icon"><use href="#i-cards"/></svg>
            <b>${title}</b>
            ${due ? `${due} more ${plural(due, 'word')} to repeat or learn` : later ? `The next review is ${new Date(next).toLocaleDateString('en-GB', { day: 'numeric', month: 'long' })}` : ''}
        </div>
        ${due ? '<button class="btn btn-primary btn-wide" onclick="startAnkiExercise()">Continue</button>' : ''}
        ${!due && later ? `
            <button class="btn btn-soft btn-wide" onclick="startAnkiExercise(true)">Practise anyway</button>
            <p class="hint">It doesn’t change the schedule</p>` : ''}
    `;
    window.scrollTo(0, 0);
}

function renderAnkiCard() {
    const { words, currentIndex, isEarly } = state.ankiState;
    const word = words[currentIndex];

    showExerciseView('anki-view');
    setSessionProgress('exercise', `${currentIndex + 1} / ${words.length}`, currentIndex / words.length);

    document.getElementById('anki-view').innerHTML = `
        <div class="anki-card" id="anki-card">
            <div class="anki-side" id="anki-greek" role="button" tabindex="0" onclick="revealAnkiSide('greek')">
                <b>Greek</b><span class="muted">Tap to reveal</span>
            </div>
            <div class="anki-side" id="anki-russian" role="button" tabindex="0" onclick="revealAnkiSide('russian')">
                <b>${escapeHtml(getLanguageName())}</b><span class="muted">Tap to reveal</span>
            </div>
        </div>

        <div id="anki-rating" class="anki-rating hidden">
            ${isEarly ? '<button class="btn btn-primary btn-wide" onclick="nextAnkiCard()">Next</button>' : `
            <p class="hint">How easy was it to recall?</p>
            <div class="btn-row">
                <button class="btn rate-hard" onclick="rateAnkiCard(0)">Hard</button>
                <button class="btn rate-normal" onclick="rateAnkiCard(3)">Good</button>
                <button class="btn rate-easy" onclick="rateAnkiCard(5)">Easy</button>
            </div>`}
        </div>

        <div class="anki-tools">
            <button id="anki-example-btn" class="btn btn-soft" onclick="loadAnkiExample()">Example</button>
            <button class="btn btn-soft" onclick="showWordDetailsModal(${jsArg(word.id)})">Forms</button>
            <button class="btn btn-soft" onclick="nextAnkiCard()">Skip</button>
        </div>
        <div id="anki-example" class="card anki-example hidden"></div>
    `;
    onLongPress(document.getElementById('anki-card'), () => showWordDetailsModal(word.id));
    window.scrollTo(0, 0);
}

function revealAnkiSide(side) {
    const word = state.ankiState.words[state.ankiState.currentIndex];
    const key = side === 'greek' ? 'greekRevealed' : 'russianRevealed';
    if (state.ankiState[key]) return;
    state.ankiState[key] = true;

    const text = side === 'greek' ? word.displayGreek || word.greek : word.displayRussian || word.russian;
    const el = document.getElementById(`anki-${side}`);
    el.removeAttribute('role');
    el.removeAttribute('tabindex');
    el.innerHTML = `
        <span class="${side}">${escapeHtml(text)}</span>
        ${side === 'greek' && word.word_type ? `<span class="muted">${escapeHtml(wordTypeName(word.word_type))}</span>` : ''}
        ${speakButton(text, side)}
    `;

    if (state.ankiState.greekRevealed && state.ankiState.russianRevealed) {
        document.getElementById('anki-rating').classList.remove('hidden');
    }
}


async function rateAnkiCard(rating) {
    const { id } = state.ankiState.words[state.ankiState.currentIndex];
    // The list of words may be loaded again in the meantime
    const update = schedule => Object.assign(state.learningWords.find(w => w.id === id) || {}, schedule);
    const { srs_next_review: previous } = findWord(id) || {};
    // The server knows the exact date, until it answers the word must not get into the next deck
    update({ srs_next_review: new Date(Date.now() + 86400000).toISOString() });
    nextAnkiCard();

    try {
        const { ok, ...schedule } = await apiRequest('anki-rate', {
            method: 'POST',
            body: JSON.stringify({ word_id: id, rating })
        });
        update(schedule);
    } catch (error) {
        console.error('SRS rating failed', error);
        update({ srs_next_review: previous });
        notify('The rating wasn’t saved', { isError: true });
    }
}

async function loadAnkiExample() {
    const word = state.ankiState.words[state.ankiState.currentIndex];
    const container = document.getElementById('anki-example');
    const button = document.getElementById('anki-example-btn');

    container.classList.remove('hidden');
    container.innerHTML = '<div class="inline-loading"><div class="loader loader-small"></div><span>Creating an example…</span></div>';
    button.disabled = true;

    try {
        const data = await apiRequest(`exercise?word_id=${word.id}&direction=greek_to_russian`);
        container.innerHTML = `
            <p class="greek">${speakButton(data.sentence, 'greek')}${escapeHtml(data.sentence)}</p>
            <p>${speakButton(data.sentence_translation, 'russian')}${escapeHtml(data.sentence_translation)}</p>
        `;
        button.textContent = 'Another one';
    } catch (error) {
        console.error('Error loading anki example:', error);
        container.classList.add('hidden');
        // The next card has its own elements
        if (container.isConnected) notify('Couldn’t create an example', { isError: true });
    } finally {
        button.disabled = false;
    }
}

function nextAnkiCard() {
    state.ankiState.currentIndex++;
    if (state.ankiState.currentIndex < state.ankiState.words.length) {
        showAnkiCard();
    } else {
        renderAnkiEnd('All cards done');
    }
}


async function validateMatchingResults(results) {
    try {
        await apiRequest('validate-matching', {
            method: 'POST',
            body: JSON.stringify({
                results: results,
                direction: state.currentExercise.direction
            })
        });
    } catch (error) {
        console.error('Error validating matching results:', error);
    }
}

async function updateWordLists(wordId, lists) {
    try {
        const data = await apiRequest(`words/${wordId}`, {
            method: 'PATCH',
            body: JSON.stringify({ lists })
        });
        return data;
    } catch (error) {
        console.error('Error updating word lists:', error);
        throw error;
    }
}

// ========== Lists Management ==========

function getAllListNames() {
    /**
     * Get all unique list names from all words
     */
    const listsSet = new Set();

    state.learningWords.forEach(word => {
        if (word.lists && Array.isArray(word.lists)) {
            word.lists.forEach(listName => listsSet.add(listName));
        }
    });

    state.learnedWords.forEach(word => {
        if (word.lists && Array.isArray(word.lists)) {
            word.lists.forEach(listName => listsSet.add(listName));
        }
    });

    return Array.from(listsSet).sort();
}

function getListStats(listName) {
    /**
     * Get statistics for a list
     */
    let learningCount = 0;
    let learnedCount = 0;

    state.learningWords.forEach(word => {
        if (word.lists && word.lists.includes(listName)) {
            learningCount++;
        }
    });

    state.learnedWords.forEach(word => {
        if (word.lists && word.lists.includes(listName)) {
            learnedCount++;
        }
    });

    return {
        learning: learningCount,
        learned: learnedCount,
        total: learningCount + learnedCount
    };
}

function getWordsByList(listName) {
    /**
     * Get all words (learning + learned) for a specific list
     */
    const learning = state.learningWords.filter(w =>
        w.lists && w.lists.includes(listName)
    );
    const learned = state.learnedWords.filter(w =>
        w.lists && w.lists.includes(listName)
    );

    return { learning, learned };
}

async function addWordToList(wordId, listName) {
    /**
     * Add a word to a list
     */
    // Find word in learning or learned
    let word = state.learningWords.find(w => w.id === wordId);
    let isLearning = true;

    if (!word) {
        word = state.learnedWords.find(w => w.id === wordId);
        isLearning = false;
    }

    if (!word) {
        console.error('Word not found:', wordId);
        return false;
    }

    // Initialize lists if needed
    if (!word.lists) {
        word.lists = [];
    }

    // Add list if not already present
    if (!word.lists.includes(listName)) {
        word.lists.push(listName);

        // Update on backend
        try {
            await updateWordLists(wordId, word.lists);

            // Refresh lists
            state.lists = getAllListNames();
            renderLists();

            return true;
        } catch (error) {
            // Revert on error
            word.lists = word.lists.filter(l => l !== listName);
            console.error('Failed to add word to list:', error);
            return false;
        }
    }

    return true;
}

async function removeWordFromList(wordId, listName) {
    /**
     * Remove a word from a list
     */
    // Find word in learning or learned
    let word = state.learningWords.find(w => w.id === wordId);

    if (!word) {
        word = state.learnedWords.find(w => w.id === wordId);
    }

    if (!word || !word.lists) {
        return false;
    }

    // Remove list
    const index = word.lists.indexOf(listName);
    if (index > -1) {
        word.lists.splice(index, 1);

        // Update on backend
        try {
            await updateWordLists(wordId, word.lists);

            // Refresh lists
            state.lists = getAllListNames();
            renderLists();

            return true;
        } catch (error) {
            // Revert on error
            word.lists.push(listName);
            console.error('Failed to remove word from list:', error);
            return false;
        }
    }

    return false;
}

async function renameList(oldName, newName) {
    /**
     * Rename a list across all words
     */
    if (!oldName || !newName || oldName === newName) {
        return false;
    }

    const updates = [];

    // Update all words with this list
    const allWords = [...state.learningWords, ...state.learnedWords];

    for (const word of allWords) {
        if (word.lists && word.lists.includes(oldName)) {
            const index = word.lists.indexOf(oldName);
            word.lists[index] = newName;
            updates.push(updateWordLists(word.id, word.lists));
        }
    }

    try {
        await Promise.all(updates);

        // Refresh lists
        state.lists = getAllListNames();
        renderLists();

        return true;
    } catch (error) {
        console.error('Failed to rename list:', error);
        // Reload words to revert
        await loadWords();
        await loadLearnedWords();
        return false;
    }
}

async function deleteList(listName) {
    /**
     * Delete a list from all words
     */
    const updates = [];

    // Remove list from all words
    const allWords = [...state.learningWords, ...state.learnedWords];

    for (const word of allWords) {
        if (word.lists && word.lists.includes(listName)) {
            word.lists = word.lists.filter(l => l !== listName);
            updates.push(updateWordLists(word.id, word.lists));
        }
    }

    try {
        await Promise.all(updates);

        // Refresh lists
        state.lists = getAllListNames();
        renderLists();

        return true;
    } catch (error) {
        console.error('Failed to delete list:', error);
        // Reload words to revert
        await loadWords();
        await loadLearnedWords();
        return false;
    }
}

// ========== Word Details & Long Press ==========

function detectLanguage(text) {
    /**
     * Returns 'greek', 'translation' (any other letters) or 'unknown'
     */
    const letters = text.match(/\p{L}/gu) || [];
    if (letters.length === 0) return 'unknown';
    const greek = letters.filter(letter => /\p{Script=Greek}/u.test(letter));
    return greek.length > letters.length / 2 ? 'greek' : 'translation';
}

async function getWordDetails(wordId) {
    try {
        const data = await apiRequest(`word-details/${wordId}`);
        return data;
    } catch (error) {
        console.error('Error getting word details:', error);
        throw error;
    }
}

async function getWordFormsByText(greekWord, russianWord = '', wordType = 'unknown') {
    try {
        const data = await apiRequest('word-forms', {
            method: 'POST',
            body: JSON.stringify({
                greek: greekWord,
                russian: russianWord,
                word_type: wordType
            })
        });
        return data;
    } catch (error) {
        console.error('Error getting word forms by text:', error);
        throw error;
    }
}

async function translateToGreek(text) {
    try {
        return await apiRequest('translate', {
            method: 'POST',
            body: JSON.stringify({ text })
        });
    } catch (error) {
        console.error('Error translating to Greek:', error);
        throw error;
    }
}

async function speakText(text, language = 'auto') {
    try {
        const url = `/greek/api/speak`;

        const response = await fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-Telegram-Init-Data': tg?.initData || ''
            },
            body: JSON.stringify({
                text: text,
                language: language
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error ${response.status}`);
        }

        // Check content type to determine response type
        const contentType = response.headers.get('Content-Type');

        if (contentType && contentType.includes('audio/mpeg')) {
            // Response is audio file (blob) - for words
            const blob = await response.blob();
            return { type: 'blob', data: blob };
        } else {
            // Response is JSON with URL - for sentences
            const json = await response.json();
            return { type: 'url', data: json.audio_url };
        }
    } catch (error) {
        console.error('Error generating speech:', error);
        throw error;
    }
}

async function playSpeech(text, language = 'auto', buttonElement = null) {
    let objectUrl = null;
    const finish = () => {
        if (buttonElement) {
            buttonElement.disabled = false;
            buttonElement.classList.remove('loading');
        }
        if (objectUrl) URL.revokeObjectURL(objectUrl);
        objectUrl = null;
    };

    if (buttonElement) {
        buttonElement.disabled = true;
        buttonElement.classList.add('loading');
    }

    try {
        // Words come as a file, sentences as a link
        const result = await speakText(text, language);
        if (result.type === 'blob') objectUrl = URL.createObjectURL(result.data);

        const audio = new Audio(objectUrl || result.data);
        audio.onended = finish;
        audio.onerror = finish;
        await audio.play();
    } catch (error) {
        console.error('Error playing speech:', error);
        finish();
        notify('Couldn’t play the audio', { isError: true });
    }
}

function onLongPress(element, callback) {
    let timer = null;
    let isPressed = false;

    const start = (e) => {
        isPressed = false;
        if (e.target.closest('.icon-btn')) return;
        clearTimeout(timer);
        timer = setTimeout(() => {
            isPressed = true;
            tg?.HapticFeedback?.impactOccurred('medium');
            callback();
        }, 500);
    };
    const cancel = () => clearTimeout(timer);

    element.addEventListener('pointerdown', start);
    ['pointerup', 'pointercancel', 'pointerleave'].forEach(name => element.addEventListener(name, cancel));
    element.addEventListener('touchmove', cancel, { passive: true });
    element.addEventListener('contextmenu', e => e.preventDefault());
    // Releasing the finger must not count as an answer
    element.addEventListener('click', (e) => {
        if (!isPressed) return;
        isPressed = false;
        e.preventDefault();
        e.stopImmediatePropagation();
    }, true);
}


// Several words may be opened one after another, only the last one is shown
function openWordDetails(word) {
    renderWordDetailsHead(word);
    document.getElementById('word-forms-list').innerHTML = '';
    document.getElementById('word-details-actions').innerHTML = '';
    document.getElementById('word-details-loading').classList.remove('hidden');
    openModal('word-details-modal');
    return ++state.detailsRequest;
}

function renderWordDetailsHead({ greek, russian, word_type, note }) {
    document.getElementById('word-details-greek').textContent = greek || '…';
    document.getElementById('word-details-russian').textContent = russian || '';
    document.getElementById('word-details-meta').textContent = [wordTypeName(word_type), note].filter(Boolean).join(' · ');

    const speak = document.getElementById('word-details-speak');
    speak.classList.toggle('hidden', !greek);
    speak.onclick = () => playSpeech(greek, 'greek', speak);
    const copy = document.getElementById('word-details-copy');
    copy.classList.toggle('hidden', !greek);
    copy.onclick = () => copyText(greek);
}

function renderAddWordAction(greek) {
    document.getElementById('word-details-actions').innerHTML = `
        <button class="btn btn-primary btn-wide" onclick="addWordFromDetails(${jsArg(greek)}, this)">Add to learning</button>
    `;
}

function failWordDetails(request, error) {
    console.error('Error loading word details:', error);
    if (request !== state.detailsRequest) return;
    document.getElementById('word-details-loading').classList.add('hidden');
    document.getElementById('word-forms-list').innerHTML = '<p class="muted">Couldn’t load the word forms</p>';
}

const FORM_LABELS = {
    'lemma': 'Base form', 'base form': 'Base form', 'participle': 'Participle',
    'present': 'Present', 'aorist': 'Past (aorist)', 'future': 'Future',
    'imperative singular': 'Imperative, singular', 'imperative plural': 'Imperative, plural'
};
const FORM_LABEL_WORDS = {
    masculine: 'masculine', feminine: 'feminine', neuter: 'neuter',
    nominative: 'nominative', genitive: 'genitive', accusative: 'accusative', vocative: 'vocative',
    singular: 'singular', plural: 'plural'
};

function translateFormLabel(label) {
    const known = FORM_LABELS[label.toLowerCase()];
    if (known) return known;
    const words = label.toLowerCase().split(/\s+/).map(word => FORM_LABEL_WORDS[word]);
    if (!words.every(Boolean)) return label;
    const text = words.join(', ');
    return text[0].toUpperCase() + text.slice(1);
}

function renderWordForms(forms) {
    document.getElementById('word-details-loading').classList.add('hidden');

    const visible = (forms || []).filter(form => form.greek && form.label !== 'Word type');
    let lastGroup = '';
    document.getElementById('word-forms-list').innerHTML = visible.map(form => {
        // "Present / εγώ" is a row of the "Present" group
        const [first, ...rest] = String(form.label || '').split(' / ');
        const group = rest.length ? translateFormLabel(first) : '';
        const label = rest.length ? rest.join(' / ') : translateFormLabel(first);
        const title = group && group !== lastGroup ? `<div class="forms-title">${escapeHtml(group)}</div>` : '';
        lastGroup = group;
        return `
            ${title}
            <div class="form-row">
                <div class="form-label">${escapeHtml(label)}</div>
                <div class="form-value"><span class="greek" lang="el">${escapeHtml(form.greek)}</span><small>${escapeHtml(form.russian)}</small></div>
                <div class="form-actions">
                    ${speakButton(form.greek, 'greek')}
                    <button class="icon-btn" onclick="copyText(${jsArg(form.greek)})" aria-label="Copy">${icon('copy')}</button>
                </div>
            </div>
        `;
    }).join('') || '<p class="muted">No forms found for this word</p>';
}

async function showWordDetailsModal(wordId) {
    const word = findWord(wordId);
    if (!word) {
        console.error('Word not found:', wordId);
        return;
    }

    const request = openWordDetails({ ...word, note: word.level });

    // During an exercise the word must not disappear
    if (isScreenActive('main-screen')) {
        const isLearned = state.learnedWords.includes(word);
        const id = jsArg(word.id);
        document.getElementById('word-details-actions').innerHTML = `
            <div class="btn-row">
                ${isLearned ? '' : `<button class="btn btn-danger" onclick="deleteWord(${id})">Delete</button>`}
                <button class="btn btn-soft" onclick="showEditWordModal(${id})">Edit</button>
                ${isLearned
                    ? `<button class="btn btn-primary" onclick="moveToLearning(${id})">Learn again</button>`
                    : `<button class="btn btn-primary" onclick="markWordAsLearned(${id})">Learned</button>`}
            </div>
        `;
    }

    try {
        const details = await getWordDetails(wordId);
        if (request === state.detailsRequest) renderWordForms(details.forms);
    } catch (error) {
        failWordDetails(request, error);
    }
}

async function showWordDetailsModalByText(wordText) {
    const search = wordText.toLowerCase().trim();
    // Whole words only: short ones like "a" are a part of almost everything
    const isFound = text => text === search || text.split(/[^\p{L}\p{M}'’-]+/u).includes(search);
    const word = [...state.learningWords, ...state.learnedWords].find(w =>
        isFound(w.greek.toLowerCase()) || isFound(w.russian.toLowerCase())
    );
    const language = detectLanguage(wordText);

    if (word) {
        await showWordDetailsModal(word.id);
    } else if (language === 'translation') {
        await showWordDetailsModalForTranslation(wordText);
    } else if (language === 'greek') {
        await showWordDetailsModalForArbitraryWord(wordText);
    }
}

async function showWordDetailsModalForTranslation(text) {
    const request = openWordDetails({ russian: text, note: 'translating…' });
    try {
        const translation = await translateToGreek(text);
        if (request !== state.detailsRequest) return;
        if (!translation.greek) throw new Error('Translation failed');

        renderWordDetailsHead({ ...translation, russian: text, note: 'not in your words' });
        renderAddWordAction(translation.greek);

        const details = await getWordFormsByText(translation.greek, text, translation.word_type);
        if (request !== state.detailsRequest) return;
        renderAddWordAction(details.lemma || translation.greek);
        renderWordForms(details.forms);
    } catch (error) {
        failWordDetails(request, error);
    }
}

async function showWordDetailsModalForArbitraryWord(greekWord) {
    const note = 'not in your words';
    const request = openWordDetails({ greek: greekWord, note });
    renderAddWordAction(greekWord);
    try {
        const details = await getWordFormsByText(greekWord);
        if (request !== state.detailsRequest) return;
        renderWordDetailsHead({
            greek: greekWord, russian: details.russian || details.lemma_russian, word_type: details.word_type, note
        });
        renderAddWordAction(details.lemma || greekWord);
        renderWordForms(details.forms);
    } catch (error) {
        failWordDetails(request, error);
    }
}

async function addWordFromDetails(greekWord, button) {
    setBusy(button, true);
    try {
        const data = await apiRequest('add-word', {
            method: 'POST',
            body: JSON.stringify({ word: greekWord, language: 'greek' })
        });
        closeModal('word-details-modal');
        notify(`Added: ${data.word.greek} — ${data.word.russian}`);
        await loadWords();
    } catch (error) {
        console.error('Error adding word from details:', error);
        notify(error.message || 'Couldn’t add the word', { isError: true });
    } finally {
        setBusy(button, false);
    }
}


// ========== UI Rendering Functions ==========

function stripAccents(str) {
    return str.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
}

function filterWords(words, searchQuery) {
    /**
     * Filter words by search query (searches in both Greek and translations)
     * @param {Array} words - Array of word objects
     * @param {string} searchQuery - Search query string
     * @returns {Array} Filtered array of words
     */
    if (!searchQuery || searchQuery.trim() === '') {
        return words;
    }

    const query = stripAccents(searchQuery.toLowerCase().trim());

    return words.filter(word => {
        const greekMatch = stripAccents(word.greek.toLowerCase()).includes(query);
        const russianMatch = stripAccents(word.russian.toLowerCase()).includes(query);
        return greekMatch || russianMatch;
    });
}

const WORD_TYPES = {
    noun: 'noun', verb: 'verb', adjective: 'adjective', adverb: 'adverb', pronoun: 'pronoun',
    preposition: 'preposition', conjunction: 'conjunction', interjection: 'interjection', numeral: 'numeral',
    particle: 'particle', phrase: 'phrase', other: 'other'
};

function wordTypeName(type) {
    if (!type || type === 'unknown') return '';
    return WORD_TYPES[type.toLowerCase()] || type;
}

const greekCollator = new Intl.Collator('el', { sensitivity: 'base' });

function compareWords(a, b) {
    return greekCollator.compare(a.greek, b.greek);
}

function findWord(wordId) {
    return state.learningWords.find(w => w.id === wordId) || state.learnedWords.find(w => w.id === wordId);
}

function renderHero() {
    const count = state.learningWords.length;
    document.getElementById('hero-count').textContent = count.toLocaleString('en');
    document.getElementById('hero-caption').textContent = `${plural(count, 'word')} to learn`;
    document.getElementById('practice-btn').disabled = count === 0;

    const days = state.stats.streak_days || 0;
    const streak = document.getElementById('hero-streak');
    streak.classList.toggle('hidden', days === 0);
    streak.innerHTML = `${icon('flame')}${days}-day streak`;
}

const WORDS_PAGE = 60;
const WORD_FILTERS = [['', 'All'], ['noun', 'Nouns'], ['verb', 'Verbs'], ['adjective', 'Adjectives'], ['rest', 'Other']];

function getVisibleWords() {
    const words = state.wordsView === 'learned' ? state.learnedWords : state.learningWords;
    const type = state.wordsTypeFilter;
    const mainTypes = ['noun', 'verb', 'adjective'];
    return filterWords(words, state.wordsQuery).filter(word =>
        !type || (type === 'rest' ? !mainTypes.includes(word.word_type) : word.word_type === type)
    );
}

function renderWordRow(word) {
    const isLearned = state.wordsView === 'learned';
    const total = (isLearned ? word.total_exercises : word.exercise_count) || 0;
    const correct = (isLearned ? word.total_correct : word.correct_count) || 0;
    const id = jsArg(word.id);
    return `
        <div class="row" role="button" tabindex="0" onclick="showWordDetailsModal(${id})">
            <div class="row-main">
                <div class="row-greek" lang="el">${escapeHtml(word.greek)}</div>
                <div class="row-russian">${escapeHtml(word.russian)}</div>
                ${total > 0 ? `<div class="row-meta">${correct} of ${total} correct</div>` : ''}
            </div>
            ${speakButton(word.greek, 'greek')}
            ${isLearned
                ? `<button class="icon-btn" onclick="event.stopPropagation(); moveToLearning(${id})" aria-label="Learn again">${icon('back')}</button>`
                : `<button class="icon-btn good" onclick="event.stopPropagation(); markWordAsLearned(${id})" aria-label="Mark as learned">${icon('check')}</button>`}
        </div>
    `;
}

// There may be thousands of words, so the rest of them appear while scrolling
function renderWords(isNewQuery = false) {
    if (isNewQuery) state.wordsShown = WORDS_PAGE;
    renderHero();

    document.getElementById('learning-count').textContent = state.learningWords.length;
    document.getElementById('learned-count').textContent = state.learnedWords.length;
    document.querySelectorAll('#words-view button').forEach(button => {
        button.classList.toggle('active', button.dataset.view === state.wordsView);
    });
    document.getElementById('words-type-chips').innerHTML = WORD_FILTERS.map(([type, title]) => `
        <button class="chip ${type === state.wordsTypeFilter ? 'active' : ''}" data-type="${type}">${title}</button>
    `).join('');

    const container = document.getElementById('words-list');
    const words = getVisibleWords();
    const isEmpty = (state.wordsView === 'learned' ? state.learnedWords : state.learningWords).length === 0;

    if (words.length === 0) {
        if (!isEmpty) {
            container.innerHTML = emptyState('search', 'Nothing found', 'Try another search or part of speech');
        } else if (state.wordsView === 'learned') {
            container.innerHTML = emptyState('check', 'Nothing here yet', 'Tick the words you already know');
        } else {
            container.innerHTML = emptyState('book', 'No words yet', 'Find words on a topic or add your own');
        }
        return;
    }

    container.innerHTML = `<div class="rows">${words.slice(0, state.wordsShown).map(renderWordRow).join('')}</div>`;
    if (words.length > state.wordsShown) {
        const more = document.createElement('button');
        more.className = 'btn btn-wide muted';
        more.textContent = 'Show more';
        more.onclick = showMoreWords;
        container.append(more);
        moreWordsObserver.disconnect();
        moreWordsObserver.observe(more);
    }
}

function showMoreWords() {
    const words = getVisibleWords();
    const rows = document.querySelector('#words-list .rows');
    const more = rows?.nextElementSibling;
    if (!more) return;

    rows.insertAdjacentHTML('beforeend', words.slice(state.wordsShown, state.wordsShown + WORDS_PAGE).map(renderWordRow).join(''));
    state.wordsShown += WORDS_PAGE;
    // Observed again, because it may be still visible
    moreWordsObserver.disconnect();
    if (state.wordsShown >= words.length) {
        more.remove();
    } else {
        moreWordsObserver.observe(more);
    }
}

const moreWordsObserver = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) showMoreWords();
}, { rootMargin: '600px' });


function renderStats() {
    const container = document.getElementById('stats-content');
    const stats = state.stats;
    const learning = state.learningWords.length;
    const learned = state.learnedWords.length;

    const meter = (title, value, total, details) => {
        const percent = total > 0 ? Math.round(100 * value / total) : 0;
        return `
            <div class="card">
                <div class="meter-head"><span>${title}</span><span>${percent}%</span></div>
                <div class="progress"><div style="width: ${percent}%"></div></div>
                <div class="row-meta" style="margin-top: 8px">${details}</div>
            </div>
        `;
    };
    const direction = (title, data) => meter(
        title, data?.correct || 0, data?.total || 0, `${data?.correct || 0} of ${data?.total || 0} correct`
    );
    const words = meter('Words learned', learned, learning + learned, `${learned} learned, ${learning} to learn`);

    if (!stats.total_exercises) {
        container.innerHTML = words + emptyState('chart', 'No exercises yet', 'Your accuracy will appear after the first practice');
        return;
    }

    const days = stats.streak_days || 0;
    container.innerHTML = `
        <div class="tiles">
            <div class="card">
                <div class="tile-value">${Math.round((stats.accuracy || 0) * 100)}%</div>
                <div class="muted">correct answers</div>
            </div>
            <div class="card">
                <div class="tile-value">${days}</div>
                <div class="muted">day streak</div>
            </div>
        </div>
        ${words}
        ${direction(`Greek to ${getLanguageName()}`, stats.greek_to_russian)}
        ${direction(`${getLanguageName()} to Greek`, stats.russian_to_greek)}
    `;
}

function renderLists() {
    const container = document.getElementById('lists-container');

    if (state.lists.length === 0) {
        container.innerHTML = emptyState('list', 'No lists yet', 'Group words by topic to practice them separately');
        return;
    }

    container.innerHTML = `<div class="stack">${state.lists.map(listName => {
        const stats = getListStats(listName);
        const percent = stats.total ? Math.round(100 * stats.learned / stats.total) : 0;
        return `
            <button class="card" onclick="openManageListModal(${jsArg(listName)})">
                <div class="card-head"><div class="card-title">${escapeHtml(listName)}</div>${icon('chevron')}</div>
                <div class="muted">${stats.total} ${plural(stats.total, 'word')}, ${stats.learned} learned</div>
                <div class="progress"><div style="width: ${percent}%"></div></div>
            </button>
        `;
    }).join('')}</div>`;
}

function renderListRow(word, note, button) {
    return `
        <div class="row">
            <div class="row-main">
                <div class="row-greek" lang="el">${escapeHtml(word.greek)}</div>
                <div class="row-russian">${escapeHtml(word.russian)}</div>
                ${note ? `<div class="row-meta">${note}</div>` : ''}
            </div>
            ${button}
        </div>
    `;
}

function renderManageListModal(listName) {
    const { learning, learned } = getWordsByList(listName);
    const count = learning.length + learned.length;

    document.getElementById('manage-list-title').textContent = listName;
    document.getElementById('manage-list-count').textContent = `${count} ${plural(count, 'word')}`;
    document.getElementById('practice-list-btn').disabled = learning.length === 0;

    const row = (word, note) => renderListRow(word, note, `
        <button class="icon-btn" onclick="removeWordFromListUI(${jsArg(word.id)}, ${jsArg(listName)})" aria-label="Remove from list">${icon('close')}</button>
    `);
    document.getElementById('list-words-container').innerHTML = count === 0
        ? '<p class="muted">No words in this list yet, add some below</p>'
        : `<div class="rows">${learning.map(w => row(w)).join('')}${learned.map(w => row(w, 'learned')).join('')}</div>`;

    renderAvailableWordsForList(listName);
}

const AVAILABLE_WORDS_LIMIT = 50;

function renderAvailableWordsForList(listName) {
    const query = document.getElementById('add-to-list-search').value;
    const words = filterWords([...state.learningWords, ...state.learnedWords], query)
        .filter(word => !word.lists?.includes(listName))
        .sort(compareWords);
    const container = document.getElementById('available-words-container');

    if (words.length === 0) {
        container.innerHTML = `<p class="muted">${query ? 'Nothing found' : 'All words are already in this list'}</p>`;
        return;
    }

    const rows = words.slice(0, AVAILABLE_WORDS_LIMIT).map(word => renderListRow(word, '', `
        <button class="icon-btn good" onclick="addWordToListUI(${jsArg(word.id)}, ${jsArg(listName)})" aria-label="Add to list">${icon('plus')}</button>
    `)).join('');
    const rest = words.length - AVAILABLE_WORDS_LIMIT;
    container.innerHTML = `
        <div class="rows">${rows}</div>
        ${rest > 0 ? `<p class="hint" style="margin-top: 12px">${rest} more, use search to find the one you need</p>` : ''}
    `;
}

function renderMatchingExercise() {
    const { pairs } = state.currentExercise;
    const right = [...pairs].sort(() => Math.random() - 0.5);

    const card = (pair, side, language) => `
        <div class="matching-card ${language}" data-id="${escapeHtml(pair.word_id)}" data-side="${side}">
            <span>${escapeHtml(pair[language])}</span>
            ${language === 'greek' ? speakButton(pair.greek, 'greek') : ''}
        </div>
    `;

    showExerciseView('matching-view');
    setSessionProgress('exercise', `0 / ${pairs.length}`, 0);
    document.getElementById('matching-view').innerHTML = `
        <div class="task"><div class="task-label">Match each word with its translation</div></div>
        <div class="matching-container">
            ${pairs.map((pair, i) => card(pair, 'left', 'greek') + card(right[i], 'right', 'russian')).join('')}
        </div>
        <p class="hint" style="margin-top: 16px">Hold a card to see the word forms</p>
    `;
    document.querySelectorAll('.matching-card').forEach(el => {
        onLongPress(el, () => showWordDetailsModal(el.dataset.id));
        el.addEventListener('click', () => handleMatchingCardClick(el));
    });
    window.scrollTo(0, 0);
}

function handleMatchingCardClick(card) {
    const matching = state.matchingState;
    if (matching.locked || card.classList.contains('matched')) return;

    const key = card.dataset.side === 'left' ? 'selectedLeft' : 'selectedRight';
    matching[key]?.classList.remove('selected');
    matching[key] = card;
    card.classList.add('selected');

    const { selectedLeft, selectedRight } = matching;
    if (!selectedLeft || !selectedRight) return;

    const cards = [selectedLeft, selectedRight];
    const isCorrect = selectedLeft.dataset.id === selectedRight.dataset.id;
    tg?.HapticFeedback?.notificationOccurred(isCorrect ? 'success' : 'error');
    matching.selectedLeft = null;
    matching.selectedRight = null;

    if (!isCorrect) {
        matching.incorrectAttempts++;
        matching.locked = true;
        cards.forEach(el => el.classList.add('incorrect'));
        setTimeout(() => {
            cards.forEach(el => el.classList.remove('incorrect', 'selected'));
            matching.locked = false;
        }, 500);
        return;
    }

    cards.forEach(el => {
        el.classList.remove('selected');
        el.classList.add('matched');
    });
    matching.matchedPairs.push({ word_id: selectedLeft.dataset.id, is_correct: true });

    const done = matching.matchedPairs.length;
    const total = state.currentExercise.pairs.length;
    setSessionProgress('exercise', `${done} / ${total}`, done / total);
    if (done === total) showMatchingComplete();
}

function showMatchingComplete() {
    const total = state.currentExercise.pairs.length;
    const mistakes = state.matchingState.incorrectAttempts;

    validateMatchingResults(state.matchingState.matchedPairs);
    showResultPanel(
        true,
        'All pairs matched',
        mistakes === 0 ? 'No mistakes' : `Mistakes: ${mistakes}, accuracy ${Math.round(100 * total / (total + mistakes))}%`
    );
}

function showResultPanel(isGood, verdict, text, wordId = null) {
    const verdictEl = document.getElementById('result-verdict');
    verdictEl.textContent = verdict;
    verdictEl.className = `verdict ${isGood ? 'good' : 'bad'}`;
    document.getElementById('result-word-info').textContent = text;
    document.getElementById('result-mark-learned-btn').classList.toggle('hidden', !wordId);
    document.getElementById('exercise-result-panel').classList.remove('hidden');
}

function parseSentenceWords(sentence, correctAnswer, wordId) {
    /**
     * Parse sentence into clickable word elements.
     * Handles multi-word phrases by grouping them into a single button.
     *
     * @param {string} sentence - The sentence to parse
     * @param {string} correctAnswer - The correct answer (may be multi-word)
     * @param {string} wordId - The word ID for the correct answer
     * @returns {string} HTML string of clickable word elements
     */
    const words = sentence.split(/\s+/); // Split by whitespace

    // Punctuation inside of a word belongs to it: "don't", "l'eau"
    const clean = word => word.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{M}\p{N}]+$/gu, '');
    const correctAnswerWords = correctAnswer.trim().split(/\s+/).map(word => clean(word).toLowerCase());
    const hasExactWord = words.some(word => clean(word).toLowerCase() === correctAnswerWords[0]);
    // The answer may be only a part of a word: "eau" in "l'eau"
    const isSameWord = (word, answer) => {
        const text = clean(word).toLowerCase();
        return text === answer || (!hasExactWord && text.split(/['’-]/).includes(answer));
    };
    const isMultiWord = correctAnswerWords.length > 1;

    // If multi-word, find the starting index in the sentence
    let multiWordStartIndex = -1;
    if (isMultiWord) {
        for (let i = 0; i <= words.length - correctAnswerWords.length; i++) {
            let match = true;
            for (let j = 0; j < correctAnswerWords.length; j++) {
                if (!isSameWord(words[i + j], correctAnswerWords[j])) {
                    match = false;
                    break;
                }
            }
            if (match) {
                multiWordStartIndex = i;
                break;
            }
        }
    }

    const htmlParts = words.map((word, index) => {
        // Skip words that are part of a multi-word phrase (but not the first word)
        if (isMultiWord && multiWordStartIndex !== -1 &&
            index > multiWordStartIndex && index < multiWordStartIndex + correctAnswerWords.length) {
            return ''; // Skip this word, it's included in the multi-word button
        }

        // Clean up punctuation for comparison but keep it for display
        const cleanWord = clean(word);
        if (!cleanWord) return escapeHtml(word); // A dash is not an answer

        // Check if this is the start of a multi-word phrase
        if (isMultiWord && index === multiWordStartIndex) {
            // Create a button for the entire multi-word phrase
            const phraseWords = words.slice(index, index + correctAnswerWords.length);
            const phraseText = phraseWords.join(' ');
            const phraseClean = correctAnswer; // Use the correct answer for comparison
            const wordIdAttr = `data-word-id="${escapeHtml(wordId)}"`;
            return `<span class="sentence-word" data-word="${escapeHtml(phraseClean)}" data-index="${index}" ${wordIdAttr}>${escapeHtml(phraseText)}</span>`;
        }

        // Regular single word
        const isTargetWord = !isMultiWord && isSameWord(word, correctAnswerWords[0]);
        const wordIdAttr = isTargetWord ? `data-word-id="${escapeHtml(wordId)}"` : '';
        return `<span class="sentence-word" data-word="${escapeHtml(isTargetWord ? correctAnswer : cleanWord)}" data-index="${index}" ${wordIdAttr}>${escapeHtml(word)}</span>`;
    }).filter(html => html !== '');

    return htmlParts.join(' ');
}

function renderExercise() {
    const ex = state.currentExercise;
    const isGreek = ex.direction === 'greek_to_russian';
    const language = isGreek ? 'greek' : 'russian';
    const translationLanguage = isGreek ? 'russian' : 'greek';

    showExerciseView('sentence-view');
    setSessionProgress('exercise', `#${state.exerciseCount}`);

    document.getElementById('exercise-question').innerHTML = `
        <div class="task-label">Find the ${isGreek ? 'Greek' : escapeHtml(getLanguageName())} word in the text</div>
        <div class="task-word ${translationLanguage}">${escapeHtml(ex.translated_word)}</div>
    `;

    const sentence = document.getElementById('exercise-sentence');
    sentence.className = `sentence ${language}`;
    sentence.innerHTML = speakButton(ex.sentence, language) + parseSentenceWords(ex.sentence, ex.correct_answer, ex.word_id);
    sentence.querySelectorAll('.sentence-word').forEach(el => {
        onLongPress(el, () => el.dataset.wordId ? showWordDetailsModal(el.dataset.wordId) : showWordDetailsModalByText(el.dataset.word));
        el.addEventListener('click', () => handleWordClick(el));
    });

    const translation = document.getElementById('exercise-translation');
    translation.className = `translation ${translationLanguage}`;
    translation.innerHTML = speakButton(ex.sentence_translation, translationLanguage) + escapeHtml(ex.sentence_translation);
    window.scrollTo(0, 0);
}

async function handleWordClick(wordElement) {
    if (wordElement.classList.contains('disabled')) return;

    const ex = state.currentExercise;
    const session = state.exerciseSession;
    const allWords = document.querySelectorAll('.sentence-word');
    allWords.forEach(word => word.classList.add('disabled'));

    try {
        const result = await validateAnswer(wordElement.dataset.word);
        if (session !== state.exerciseSession) return;

        wordElement.classList.add(result.correct ? 'correct' : 'incorrect');
        if (!result.correct) {
            const normalize = text => text.replace(/[.,!?;:»«"""'()—–\-\[\]]/g, '').trim().toLowerCase();
            const correct = normalize(result.correct_answer);
            allWords.forEach(word => {
                if (normalize(word.dataset.word) === correct) word.classList.add('correct');
            });
        }
        tg?.HapticFeedback?.notificationOccurred(result.correct ? 'success' : 'error');

        const pair = [ex.correct_answer, String(ex.translated_word)];
        if (ex.direction !== 'greek_to_russian') pair.reverse();
        showResultPanel(result.correct, result.correct ? 'Correct' : 'Incorrect', pair.join(' — '), ex.word_id);
    } catch (error) {
        console.error('Error validating answer:', error);
        notify('Couldn’t check the answer', { isError: true });
        allWords.forEach(word => word.classList.remove('disabled'));
    }
}


// ========== Quiz ==========

const HTML_ESCAPES = {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'};

function escapeHtml(text) {
    return String(text ?? '').replace(/[&<>"']/g, char => HTML_ESCAPES[char]);
}

// String literal for inline handlers: onclick="fn(${jsArg(value)})"
function jsArg(text) {
    return escapeHtml(JSON.stringify(String(text ?? '')));
}

async function loadQuizzes() {
    try {
        const data = await apiRequest('quizzes');
        state.quizzes = data.quizzes || [];
        renderQuizzes();
        syncQuizPolling();
    } catch (error) {
        console.error('Error loading quizzes:', error);
        renderQuizzes();
        stopQuizPolling();
        notify('Couldn’t load quizzes', { isError: true });
    }
}

function renderQuizzes() {
    const container = document.getElementById('quiz-list');

    if (state.quizzes.length === 0) {
        container.innerHTML = emptyState('quiz', 'No quizzes yet', 'Paste your notes or an article to get questions about it');
        return;
    }

    container.innerHTML = state.quizzes.map(quiz => {
        const id = jsArg(quiz.id);
        const questions = `${quiz.question_count} ${plural(quiz.question_count, 'question')}`;
        const meta = [
            questions,
            quiz.created_at ? new Date(quiz.created_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }) : '',
            quiz.has_translation ? `translation: ${quiz.target_language}` : ''
        ].filter(Boolean).join(' · ');

        let body;
        if (quiz.status === 'generating') {
            const done = quiz.chunks_done || 0;
            const total = quiz.chunks_total || 1;
            body = `
                <div class="progress"><div style="width: ${Math.round(100 * done / total)}%"></div></div>
                <div class="row-meta status-warn" style="margin-top: 8px">Creating questions, ${done} of ${total} done</div>
            `;
        } else if (quiz.status === 'failed') {
            body = `<div class="row-meta status-bad" style="margin-top: 8px">${escapeHtml(quiz.error || 'Couldn’t create questions')}</div>`;
        } else {
            const hasScore = quiz.last_score !== null && quiz.last_score !== undefined;
            body = `
                ${hasScore ? `<div class="row-meta">Last score ${quiz.last_score} of ${quiz.last_total}, best ${quiz.best_score}</div>` : ''}
                <button class="btn btn-soft btn-wide" onclick="startQuiz(${id})">${hasScore ? 'Try again' : 'Start'}</button>
            `;
        }

        return `
            <div class="card">
                <div class="card-head">
                    <div class="card-title">${escapeHtml(quiz.title)}</div>
                    <button class="icon-btn" onclick="deleteQuiz(${id})" aria-label="Delete quiz">${icon('trash')}</button>
                </div>
                <div class="muted">${escapeHtml(meta)}</div>
                ${body}
            </div>
        `;
    }).join('');
}

function syncQuizPolling() {
    const isGenerating = state.quizzes.some(quiz => quiz.status === 'generating');

    if (isGenerating && !state.quizPollTimer) {
        state.quizPollTimer = setInterval(loadQuizzes, QUIZ_POLL_INTERVAL_MS);
    } else if (!isGenerating) {
        stopQuizPolling();
    }
}

function stopQuizPolling() {
    if (state.quizPollTimer) {
        clearInterval(state.quizPollTimer);
        state.quizPollTimer = null;
    }
}

function showCreateQuizModal() {
    document.getElementById('quiz-title-input').value = '';
    document.getElementById('quiz-content-input').value = '';
    document.getElementById('create-quiz-error').classList.add('hidden');
    updateQuizCharCounter();
    openModal('create-quiz-modal');
}


function updateQuizCharCounter() {
    const length = document.getElementById('quiz-content-input').value.length;
    const counter = document.getElementById('quiz-char-counter');
    const isTooBig = length > QUIZ_MAX_SOURCE_CHARS;

    counter.textContent = `${length.toLocaleString('en')} of ${QUIZ_MAX_SOURCE_CHARS.toLocaleString('en')} characters`;
    counter.classList.toggle('over', isTooBig);
    document.getElementById('create-quiz-confirm-btn').disabled = isTooBig || length === 0;
}

async function createQuiz() {
    const errorEl = document.getElementById('create-quiz-error');
    const button = document.getElementById('create-quiz-confirm-btn');
    if (button.classList.contains('busy')) return;

    errorEl.classList.add('hidden');
    setBusy(button, true);
    try {
        await apiRequest('quizzes', {
            method: 'POST',
            body: JSON.stringify({
                title: document.getElementById('quiz-title-input').value.trim(),
                content: document.getElementById('quiz-content-input').value,
                target_language: document.getElementById('quiz-language-select').value
            })
        });
        closeModal('create-quiz-modal');
        await loadQuizzes();
    } catch (error) {
        console.error('Error creating quiz:', error);
        errorEl.textContent = error.message;
        errorEl.classList.remove('hidden');
    } finally {
        setBusy(button, false);
    }
}

async function deleteQuiz(quizId) {
    const quiz = state.quizzes.find(x => x.id === quizId);
    if (!await confirmAction(`Delete the quiz “${quiz?.title || ''}”?`)) return;

    try {
        await apiRequest(`quizzes/${quizId}`, { method: 'DELETE' });
        await loadQuizzes();
    } catch (error) {
        console.error('Error deleting quiz:', error);
        notify('Couldn’t delete the quiz', { isError: true });
    }
}

async function startQuiz(quizId) {
    stopQuizPolling();

    try {
        const data = await apiRequest(`quizzes/${quizId}/session`);

        if (!data.questions || data.questions.length === 0) {
            notify('This quiz has no questions yet', { isError: true });
            return;
        }

        state.quizSession = {
            quizId: quizId,
            title: data.title,
            targetLanguage: data.target_language,
            questions: data.questions,
            index: 0,
            correct: 0,
            answered: false,
            lastCorrect: null,      // verdict of the current question, for re-rendering on toggle
            showTranslation: false  // sticky across questions within a session
        };

        document.getElementById('quiz-summary').classList.add('hidden');
        document.getElementById('quiz-content').classList.remove('hidden');
        showScreen('quiz-screen');
        renderQuizQuestion();
    } catch (error) {
        console.error('Error starting quiz:', error);
        notify('Couldn’t start the quiz', { isError: true });
    }
}

// Native names for the languages the backend can translate into
const QUIZ_LANG_NAMES = { Russian: 'Русский', English: 'English', Greek: 'Ελληνικά' };

function quizCurrentQuestion() {
    const session = state.quizSession;
    return session ? session.questions[session.index] : null;
}

// The question as it should currently be displayed, honouring the language toggle
function quizActiveText(question) {
    const translated = state.quizSession.showTranslation && question.question_translated;

    if (!translated) {
        return {
            question: question.question,
            options: question.options,
            explanation: question.explanation
        };
    }

    return {
        question: question.question_translated,
        options: question.options_translated,
        explanation: question.explanation_translated || question.explanation
    };
}

function renderQuizLangToggle() {
    const session = state.quizSession;
    const toggle = document.getElementById('quiz-lang-toggle');
    const question = quizCurrentQuestion();
    const isAvailable = Boolean(question?.question_translated);

    toggle.classList.toggle('hidden', !isAvailable);
    if (!isAvailable) return;

    const target = QUIZ_LANG_NAMES[session.targetLanguage] || session.targetLanguage || 'Translation';
    toggle.innerHTML = `${icon('globe')}${session.showTranslation ? 'Original' : escapeHtml(target)}`;
}

function renderQuizVerdict() {
    const session = state.quizSession;
    if (!session || !session.answered) return;

    const text = quizActiveText(quizCurrentQuestion());
    const verdict = document.getElementById('quiz-verdict');
    verdict.textContent = session.lastCorrect ? 'Correct' : 'Incorrect';
    verdict.className = `verdict ${session.lastCorrect ? 'good' : 'bad'}`;
    document.getElementById('quiz-explanation').textContent = text.explanation;
}

// Swap the visible language in place: the option buttons keep their correct/incorrect
// styling and disabled state, so toggling mid-question is safe.
function applyQuizLanguage() {
    const question = quizCurrentQuestion();
    if (!question) return;

    const text = quizActiveText(question);

    document.getElementById('quiz-question').textContent = text.question;
    document.querySelectorAll('#quiz-options .option-btn').forEach((btn, i) => {
        btn.textContent = text.options[i];
    });

    renderQuizVerdict();
    renderQuizLangToggle();
}

function toggleQuizLanguage() {
    const session = state.quizSession;
    if (!session) return;

    session.showTranslation = !session.showTranslation;
    applyQuizLanguage();
}

function renderQuizQuestion() {
    const session = state.quizSession;
    if (!session) return;

    session.answered = false;
    session.lastCorrect = null;

    const text = quizActiveText(quizCurrentQuestion());
    const total = session.questions.length;

    setSessionProgress('quiz', `${session.index + 1} / ${total}`, session.index / total);
    document.getElementById('quiz-title').textContent = session.title;
    document.getElementById('quiz-question').textContent = text.question;
    document.getElementById('quiz-options').innerHTML = text.options.map((option, i) => `
        <button class="option-btn" onclick="handleQuizOptionClick(${i})">${escapeHtml(option)}</button>
    `).join('');

    document.getElementById('quiz-result-panel').classList.add('hidden');
    renderQuizLangToggle();
    window.scrollTo(0, 0);
}

function handleQuizOptionClick(selectedIndex) {
    const session = state.quizSession;
    if (!session || session.answered) return;

    session.answered = true;

    const question = session.questions[session.index];
    const isCorrect = selectedIndex === question.correct_index;
    const buttons = document.querySelectorAll('#quiz-options .option-btn');

    buttons.forEach((btn, i) => {
        btn.disabled = true;
        if (i === question.correct_index) {
            btn.classList.add('correct');
        } else if (i === selectedIndex) {
            btn.classList.add('incorrect');
        }
    });

    if (isCorrect) {
        session.correct++;
    }

    if (tg?.HapticFeedback) {
        tg.HapticFeedback.notificationOccurred(isCorrect ? 'success' : 'error');
    }

    session.lastCorrect = isCorrect;
    renderQuizVerdict();

    const isLast = session.index === session.questions.length - 1;
    document.getElementById('quiz-next-btn').textContent = isLast ? 'Show result' : 'Next';
    document.getElementById('quiz-result-panel').classList.remove('hidden');
}

function nextQuizQuestion() {
    const session = state.quizSession;
    if (!session) return;

    if (session.index >= session.questions.length - 1) {
        finishQuiz();
        return;
    }

    session.index++;
    renderQuizQuestion();
}

async function finishQuiz() {
    const session = state.quizSession;
    if (!session) return;

    const total = session.questions.length;
    const percent = Math.round(100 * session.correct / total);

    setSessionProgress('quiz', `${total} / ${total}`, 1);
    document.getElementById('quiz-result-panel').classList.add('hidden');
    document.getElementById('quiz-content').classList.add('hidden');

    const summary = document.getElementById('quiz-summary');
    summary.innerHTML = `
        <div class="finish-mark">${icon('check').replace('class="icon"', 'class="icon" style="width:100%;height:100%"')}</div>
        <div class="quiz-score">${session.correct} of ${total}</div>
        <p class="muted">${percent}% correct answers</p>
        <button class="btn btn-primary" onclick="startQuiz(${jsArg(session.quizId)})">Try again</button>
        <button class="btn btn-soft" onclick="exitQuiz()">Back to quizzes</button>
    `;
    summary.classList.remove('hidden');

    try {
        await apiRequest(`quizzes/${session.quizId}/result`, {
            method: 'POST',
            body: JSON.stringify({ correct: session.correct, total: total })
        });
    } catch (error) {
        console.error('Error recording quiz result:', error);
        notify('The result wasn’t saved', { isError: true });
    }
}

function exitQuiz() {
    state.quizSession = null;
    document.getElementById('quiz-result-panel').classList.add('hidden');
    showScreen('main-screen');
    loadQuizzes();
}

// ========== Screen Management ==========

function icon(name) {
    return `<svg class="icon"><use href="#i-${name}"/></svg>`;
}

function speakButton(text, language) {
    return `<button class="icon-btn" onclick="event.stopPropagation(); playSpeech(${jsArg(text)}, '${language}', this)" aria-label="Pronounce">${icon('sound')}</button>`;
}

async function copyText(text) {
    let isCopied = false;
    try {
        await navigator.clipboard.writeText(text);
        isCopied = true;
    } catch (error) {
        // Some webviews have no access to the clipboard API
        const area = document.createElement('textarea');
        area.value = text;
        area.readOnly = true;
        area.style.cssText = 'position: fixed; top: 0; opacity: 0';
        document.body.append(area);
        area.select();
        area.setSelectionRange(0, text.length);
        isCopied = document.execCommand('copy');
        area.remove();
    }
    if (isCopied) notify(`Copied: ${text}`);
    else notify('Couldn’t copy the word', { isError: true });
}

function emptyState(iconName, title, text) {
    return `<div class="empty-state">${icon(iconName)}<b>${title}</b>${text}</div>`;
}

function plural(count, word) {
    return count === 1 ? word : `${word}s`;
}

function setBusy(button, isBusy) {
    button.classList.toggle('busy', isBusy);
}

let toastTimer = null;

function notify(text, { isError = false, action = null, onAction = null } = {}) {
    const toast = document.getElementById('toast');
    toast.textContent = text;
    toast.className = `toast ${isError ? 'error' : ''}`;
    if (action) {
        const button = document.createElement('button');
        button.textContent = action;
        button.onclick = () => {
            toast.classList.add('hidden');
            onAction();
        };
        toast.append(button);
    }
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.add('hidden'), action || isError ? 5000 : 2800);
}

function confirmAction(text) {
    return new Promise(resolve => {
        if (tg?.isVersionAtLeast?.('6.2')) {
            tg.showConfirm(text, resolve);
        } else {
            resolve(confirm(text));
        }
    });
}

function showScreen(screenId) {
    document.querySelectorAll('.screen').forEach(screen => {
        screen.classList.toggle('active', screen.id === screenId);
    });
    window.scrollTo(0, 0);
    syncNavigation();
}

function isScreenActive(screenId) {
    return document.getElementById(screenId).classList.contains('active');
}


function showMainScreen() {
    state.exerciseSession++;  // An exercise which is still loading must not open itself
    state.selectedListForPractice = null;
    document.getElementById('exercise-result-panel').classList.add('hidden');
    showScreen('main-screen');
    loadWords();
    loadStats();
    loadDungeon();
    loadTalk();
}


const EXERCISE_VIEWS = ['exercise-loading', 'sentence-view', 'matching-view', 'anki-view'];

function showExerciseView(viewId) {
    EXERCISE_VIEWS.forEach(id => document.getElementById(id).classList.toggle('hidden', id !== viewId));
    document.getElementById('exercise-result-panel').classList.add('hidden');
}

function showExerciseLoading() {
    if (!isScreenActive('exercise-screen')) {
        setSessionProgress('exercise', '');
        showScreen('exercise-screen');
    }
    showExerciseView('exercise-loading');
    return ++state.exerciseSession;
}

function setSessionProgress(name, text, share = null) {
    const progress = document.getElementById(`${name}-progress`);
    progress.style.visibility = share === null ? 'hidden' : '';
    progress.firstElementChild.style.width = `${Math.round(100 * (share || 0))}%`;
    document.getElementById(`${name}-counter`).textContent = text;
}


// ========== Tab Management ==========

function switchTab(tabName) {
    document.querySelectorAll('.tab').forEach(tab => {
        tab.classList.toggle('active', tab.dataset.tab === tabName);
    });
    document.querySelectorAll('.tab-panel').forEach(panel => {
        panel.classList.toggle('active', panel.id === `${tabName}-tab`);
    });
    window.scrollTo(0, 0);

    // Stop polling when leaving the quiz tab
    if (tabName !== 'quiz') {
        stopQuizPolling();
    }

    if (tabName === 'words') {
        loadWords();
        loadLearnedWords();
    } else if (tabName === 'lists') {
        state.lists = getAllListNames();
        renderLists();
    } else if (tabName === 'quiz') {
        loadQuizzes();
    } else if (tabName === 'stats') {
        loadStats();
    }
}

// ========== Modal Management ==========

function openModal(modalId) {
    const modal = document.getElementById(modalId);
    // The last opened one is above the others
    document.body.append(modal);
    modal.classList.remove('hidden');
    syncNavigation();
}

function closeModal(modalId) {
    document.getElementById(modalId).classList.add('hidden');
    if (modalId === 'word-details-modal') state.detailsRequest++;
    if (modalId === 'manage-list-modal') state.currentList = null;
    syncNavigation();
}

function getTopModal() {
    return Array.from(document.querySelectorAll('.modal:not(.hidden)')).pop();
}

// "Back" of Telegram closes a sheet first, then an exercise
function goBack() {
    const modal = getTopModal();
    if (modal) {
        closeModal(modal.id);
    } else if (isScreenActive('exercise-screen')) {
        showMainScreen();
    } else if (isScreenActive('quiz-screen')) {
        exitQuiz();
    } else if (isScreenActive('dungeon-screen')) {
        exitDungeon();
    } else if (isScreenActive('talk-screen')) {
        exitTalk();
    }
}

function syncNavigation() {
    const hasModal = Boolean(getTopModal());
    document.body.classList.toggle('locked', hasModal);
    if (!tg?.isVersionAtLeast?.('6.1')) return;
    if (hasModal || ['exercise-screen', 'quiz-screen', 'dungeon-screen', 'talk-screen'].some(isScreenActive)) {
        tg.BackButton.show();
    } else {
        tg.BackButton.hide();
    }
}


function getPracticeWords() {
    const words = state.selectedListForPractice
        ? getWordsByList(state.selectedListForPractice).learning
        : state.learningWords;
    return state.selectedWordType ? words.filter(w => w.word_type === state.selectedWordType) : words;
}

function getPracticeMode() {
    return document.querySelector('input[name="practice-mode"]:checked').value;
}

function renderPracticeOptions() {
    const mode = getPracticeMode();
    state.selectedWordType = document.querySelector('input[name="word-type"]:checked').value;

    document.querySelectorAll('#practice-modal [data-mode]').forEach(el => {
        el.classList.toggle('hidden', !el.dataset.mode.split(' ').includes(mode));
    });
    document.getElementById('sentence-verb-forms').classList.toggle('hidden', state.selectedWordType !== 'verb');
    if (state.selectedWordType && state.selectedWordType !== 'verb') {
        document.getElementById('card-verb-forms').classList.add('hidden');
    }

    const count = getPracticeWords().length;
    let problem = '';
    if (count === 0) {
        problem = 'No words to learn for this part of speech';
    } else if (mode === 'matching' && count < 10) {
        problem = `Pairs need 10 words, you have ${count}`;
    }
    let note = '';
    if (mode === 'anki' && !problem) {
        const due = getPracticeWords().filter(isWordDue).length;
        note = due ? `${due} ${plural(due, 'word')} to repeat or learn now` : 'Nothing to repeat now, you can practise without changing the schedule';
    }
    const hint = document.getElementById('practice-hint');
    hint.textContent = problem || note;
    hint.classList.toggle('hidden', !hint.textContent);
    document.getElementById('start-practice-btn').disabled = Boolean(problem);
}

function showPracticeModal(listName = null) {
    state.selectedListForPractice = listName;
    const nameEl = document.getElementById('practice-list-name');
    nameEl.textContent = listName ? `List “${listName}”` : '';
    nameEl.classList.toggle('hidden', !listName);
    renderPracticeOptions();
    openModal('practice-modal');
}

function startPractice() {
    state.exerciseType = getPracticeMode();
    state.exerciseCount = 0;
    closeModal('practice-modal');
    if (state.exerciseType === 'anki') {
        startAnkiExercise();
    } else {
        nextExercise();
    }
}

function nextExercise() {
    if (state.exerciseType === 'matching') {
        getMatchingExercise();
    } else {
        getExercise();
    }
}


function showAddCustomWordModal() {
    document.getElementById('custom-word-input').value = '';
    document.getElementById('add-word-error').classList.add('hidden');
    openModal('add-custom-word-modal');
    document.getElementById('custom-word-input').focus();
}


// The same sheet creates a list and renames the opened one
function showListNameModal(listName = null) {
    const input = document.getElementById('list-name-input');
    document.getElementById('list-name-title').textContent = listName ? 'Rename list' : 'New list';
    document.getElementById('list-name-confirm-btn').textContent = listName ? 'Save' : 'Create';
    document.getElementById('list-name-error').classList.add('hidden');
    input.value = listName || '';
    state.renamedList = listName;
    openModal('list-name-modal');
    input.focus();
}


async function saveListName() {
    const name = document.getElementById('list-name-input').value.trim();
    const button = document.getElementById('list-name-confirm-btn');
    const errorEl = document.getElementById('list-name-error');
    const oldName = state.renamedList;
    if (button.classList.contains('busy')) return;

    let error = '';
    if (!name) {
        error = 'Enter a name';
    } else if (name !== oldName && state.lists.includes(name)) {
        error = 'A list with this name already exists';
    } else if (oldName && name !== oldName) {
        // A list exists only in its words, so all of them have to be updated
        const isEmpty = getListStats(oldName).total === 0;
        setBusy(button, true);
        if (!isEmpty && !await renameList(oldName, name)) error = 'Couldn’t rename the list';
        setBusy(button, false);
    }

    errorEl.textContent = error;
    errorEl.classList.toggle('hidden', !error);
    if (error) return;

    if (!state.lists.includes(name)) {
        state.lists = [...state.lists.filter(x => x !== oldName), name].sort();
    }
    renderLists();
    closeModal('list-name-modal');
    openManageListModal(name);
}

function openManageListModal(listName) {
    state.currentList = listName;
    document.getElementById('add-to-list-search').value = '';
    renderManageListModal(listName);
    openModal('manage-list-modal');
}


async function addWordToListUI(wordId, listName) {
    if (await addWordToList(wordId, listName)) {
        renderManageListModal(listName);
    } else {
        notify('Couldn’t add the word to the list', { isError: true });
    }
}

async function removeWordFromListUI(wordId, listName) {
    if (await removeWordFromList(wordId, listName)) {
        renderManageListModal(listName);
    } else {
        notify('Couldn’t remove the word from the list', { isError: true });
    }
}


async function deleteListUI() {
    const listName = state.currentList;
    if (!listName || !await confirmAction(`Delete the list “${listName}”? The words themselves will stay.`)) return;

    if (await deleteList(listName)) {
        closeModal('manage-list-modal');
        notify('List deleted');
    } else {
        notify('Couldn’t delete the list', { isError: true });
    }
}

function practiceListUI() {
    const listName = state.currentList;
    closeModal('manage-list-modal');
    showPracticeModal(listName);
}

function showEditWordModal(wordId) {
    const word = findWord(wordId);
    if (!word) {
        console.error('Word not found:', wordId);
        return;
    }

    const type = word.word_type || '';
    const types = { '': 'not set', ...WORD_TYPES };
    // A type invented by the model must not be lost when something else is changed
    if (!(type in types)) types[type] = type;

    const select = document.getElementById('edit-word-type');
    select.innerHTML = Object.entries(types).map(([value, title]) =>
        `<option value="${escapeHtml(value)}">${escapeHtml(title)}</option>`
    ).join('');
    select.value = type;
    document.getElementById('edit-word-greek').value = word.greek;
    document.getElementById('edit-word-russian').value = word.russian;
    document.getElementById('edit-word-error').classList.add('hidden');
    document.getElementById('edit-word-modal').dataset.wordId = wordId;

    closeModal('word-details-modal');
    openModal('edit-word-modal');
}


async function saveEditedWord() {
    const wordId = document.getElementById('edit-word-modal').dataset.wordId;
    const button = document.getElementById('edit-word-save-btn');
    const errorEl = document.getElementById('edit-word-error');
    const greek = document.getElementById('edit-word-greek').value.trim();
    const russian = document.getElementById('edit-word-russian').value.trim();
    if (button.classList.contains('busy')) return;

    errorEl.classList.add('hidden');
    if (!greek || !russian) {
        errorEl.textContent = 'Enter both the word and its translation';
        errorEl.classList.remove('hidden');
        return;
    }

    setBusy(button, true);
    try {
        await editWord(wordId, { greek, russian, word_type: document.getElementById('edit-word-type').value });
        closeModal('edit-word-modal');
        notify('Word saved');
        await Promise.all([loadWords(), loadLearnedWords()]);
    } catch (error) {
        console.error('Error saving word:', error);
        errorEl.textContent = 'Couldn’t save the word';
        errorEl.classList.remove('hidden');
    } finally {
        setBusy(button, false);
    }
}

// ========== Initialization ==========

function showStartError(title, text, details = '') {
    document.getElementById('error-title').textContent = title;
    document.getElementById('error-text').textContent = text;
    document.getElementById('error-details').textContent = [
        details,
        `Telegram SDK: ${tg ? 'yes' : 'no'}`,
        `initData: ${tg?.initData ? `yes, ${tg.initData.length} characters` : 'no'}`,
        `Platform: ${tg?.platform || 'unknown'}, version ${tg?.version || 'unknown'}`,
        `Browser: ${navigator.userAgent}`,
        `Address: ${window.location.origin}${window.location.pathname}`
    ].filter(Boolean).join('\n');
    showScreen('error-screen');
}

async function initApp() {
    showScreen('loading-screen');

    try {
        const response = await fetch('/greek/api/health');
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
    } catch (error) {
        console.error('API health check failed:', error);
        showStartError('Can’t reach the server', 'Check your internet connection and try again', error.message);
        return;
    }

    if (!tg?.initData) {
        showStartError('Open the app from Telegram', 'Tap the “Greek Learning” button in the bot chat. The app doesn’t work from a direct link.');
        return;
    }

    await Promise.all([
        loadWords(),
        loadLearnedWords(),
        loadStats(),
        loadDungeon(),
        loadTalk(),
        loadSettings().catch(error => console.error('Failed to load settings:', error))
    ]);
    showScreen('main-screen');
}

// ========== Event Listeners ==========

const TOPICS = [
    ['', 'Any'], ['vacation', 'Vacation'], ['hospital', 'Hospital'], ['home', 'Home'], ['family', 'Family'], ['work', 'Work'],
    ['school', 'School'], ['food', 'Food'], ['shopping', 'Shopping'], ['travel', 'Travel'], ['nature', 'Nature'],
    ['sports', 'Sports'], ['friends', 'Friends'], ['weather', 'Weather'], ['city', 'City'], ['health issues', 'Health'],
    ['public transport', 'Transport'], ['police station', 'Police'], ['theatre, ballet, cinema, library', 'Culture'],
    ['tourist office', 'Tourism']
];

function setupTopics(containerId, onChange) {
    const container = document.getElementById(containerId);
    container.innerHTML = `
        <div class="chips">${TOPICS.map(([value, title]) => `
            <button type="button" class="chip" data-topic="${escapeHtml(value)}">${title}</button>
        `).join('')}</div>
        <input type="text" class="input" placeholder="Or your own topic" autocomplete="off">
    `;
    const input = container.querySelector('input');
    const select = (topic) => {
        container.querySelectorAll('.chip').forEach(chip => {
            chip.classList.toggle('active', chip.dataset.topic === topic);
        });
        onChange(topic);
    };

    container.addEventListener('click', (e) => {
        const chip = e.target.closest('.chip');
        if (!chip) return;
        input.value = '';
        select(chip.dataset.topic);
    });
    input.addEventListener('input', () => select(input.value.trim()));
    select('');
}

// Without it the app would ask the same questions before every training
const PRACTICE_STORAGE_KEY = 'greek_practice';

function savePracticeOptions() {
    const checked = Array.from(document.querySelectorAll('#practice-modal input:checked')).map(el => [el.name, el.value]);
    try {
        localStorage.setItem(PRACTICE_STORAGE_KEY, JSON.stringify(checked));
    } catch (error) {
        console.warn('Practice options are not saved', error);
    }
}

function restorePracticeOptions() {
    try {
        const checked = JSON.parse(localStorage.getItem(PRACTICE_STORAGE_KEY));
        if (!Array.isArray(checked)) return;
        const keys = new Set(checked.map(([name, value]) => `${name}=${value}`));
        document.querySelectorAll('#practice-modal input[type="checkbox"], #practice-modal input[type="radio"]').forEach(el => {
            // A radio group must not be left without a choice
            if (el.type === 'checkbox') el.checked = keys.has(`${el.name}=${el.value}`);
            else if (keys.has(`${el.name}=${el.value}`)) el.checked = true;
        });
    } catch (error) {
        console.warn('Practice options are not restored', error);
    }
}

function applyTheme() {
    document.documentElement.dataset.theme = tg?.colorScheme || 'light';
}

function setupTelegram() {
    applyTheme();
    if (!tg) return;
    tg.ready();
    tg.expand();
    tg.onEvent?.('themeChanged', applyTheme);
    if (tg.isVersionAtLeast?.('6.1')) {
        tg.setHeaderColor('secondary_bg_color');
        tg.setBackgroundColor('secondary_bg_color');
        tg.BackButton.onClick(goBack);
    }
    // Scrolling a sheet down must not collapse the app
    if (tg.isVersionAtLeast?.('7.7')) tg.disableVerticalSwipes();
}

document.addEventListener('DOMContentLoaded', () => {
    const on = (id, event, handler) => document.getElementById(id).addEventListener(event, handler);
    const onEnter = (id, handler) => on(id, 'keydown', (e) => {
        if (e.key === 'Enter' && !e.isComposing) handler();
    });

    setupTelegram();

    document.querySelectorAll('.tab').forEach(tab => {
        tab.addEventListener('click', () => switchTab(tab.dataset.tab));
    });

    // Sheets
    document.querySelectorAll('.modal').forEach(modal => {
        modal.addEventListener('click', (e) => {
            if (e.target === modal || e.target.closest('[data-close]')) closeModal(modal.id);
        });
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') goBack();
        // Rows are not buttons, because they have buttons inside
        if (e.key === 'Enter' && e.target.matches('[role="button"]')) e.target.click();
    });

    // Words
    on('level-select', 'change', (e) => saveLevel(e.target.value));
    on('language-select', 'change', (e) => saveLanguage(e.target.value));
    on('practice-btn', 'click', () => showPracticeModal());
    on('fetch-words-btn', 'click', () => openModal('fetch-words-modal'));
    on('add-custom-word-btn', 'click', showAddCustomWordModal);
    on('words-search-input', 'input', (e) => {
        state.wordsQuery = e.target.value;
        renderWords(true);
    });
    on('words-view', 'click', (e) => {
        const button = e.target.closest('button');
        if (!button) return;
        state.wordsView = button.dataset.view;
        renderWords(true);
    });
    on('words-type-chips', 'click', (e) => {
        const chip = e.target.closest('.chip');
        if (!chip) return;
        const scroll = e.currentTarget.scrollLeft;
        state.wordsTypeFilter = chip.dataset.type;
        renderWords(true);
        document.getElementById('words-type-chips').scrollLeft = scroll;
    });

    // Fetch words
    const countInput = document.getElementById('fetch-count-input');
    const syncCount = () => document.querySelectorAll('#fetch-count-chips .chip').forEach(chip => {
        chip.classList.toggle('active', chip.dataset.count === countInput.value);
    });
    on('fetch-count-chips', 'click', (e) => {
        const chip = e.target.closest('.chip');
        if (!chip) return;
        countInput.value = chip.dataset.count;
        syncCount();
    });
    countInput.addEventListener('input', syncCount);
    setupTopics('fetch-topics', topic => { state.fetchWordsTopic = topic; });
    on('fetch-confirm-btn', 'click', () => {
        const count = parseInt(countInput.value);
        if (count >= 1 && count <= 600) {
            fetchNewWords(count);
        } else {
            notify('Enter a number from 1 to 600', { isError: true });
        }
    });

    // Add and edit a word
    const submitWord = () => {
        const text = document.getElementById('custom-word-input').value.trim();
        if (text) addCustomWord(text);
    };
    on('add-custom-word-confirm-btn', 'click', submitWord);
    onEnter('custom-word-input', submitWord);
    on('edit-word-save-btn', 'click', saveEditedWord);
    onEnter('edit-word-greek', saveEditedWord);
    onEnter('edit-word-russian', saveEditedWord);

    // Lists
    on('create-list-btn', 'click', () => showListNameModal());
    on('list-name-confirm-btn', 'click', saveListName);
    onEnter('list-name-input', saveListName);
    on('rename-list-btn', 'click', () => {
        const listName = state.currentList;
        closeModal('manage-list-modal');
        showListNameModal(listName);
    });
    on('delete-list-btn', 'click', deleteListUI);
    on('practice-list-btn', 'click', practiceListUI);
    on('add-to-list-search', 'input', () => renderAvailableWordsForList(state.currentList));

    // Practice
    setupTopics('sentence-topics', topic => { state.sentenceTopic = topic; });
    restorePracticeOptions();
    on('practice-modal', 'change', () => {
        renderPracticeOptions();
        savePracticeOptions();
    });
    on('start-practice-btn', 'click', startPractice);
    on('exit-exercise-btn', 'click', showMainScreen);
    on('result-next-btn', 'click', nextExercise);
    on('result-mark-learned-btn', 'click', async (e) => {
        setBusy(e.target, true);
        await markWordAsLearned(state.currentExercise.word_id);
        setBusy(e.target, false);
        if (!isScreenActive('exercise-screen')) return;

        if (getPracticeWords().length > 0) {
            nextExercise();
        } else {
            showMainScreen();
            notify('All words for this practice are learned');
        }
    });

    // Quizzes
    on('new-quiz-btn', 'click', showCreateQuizModal);
    on('quiz-content-input', 'input', updateQuizCharCounter);
    on('create-quiz-confirm-btn', 'click', createQuiz);
    on('quiz-next-btn', 'click', nextQuizQuestion);
    on('exit-quiz-btn', 'click', exitQuiz);
    on('quiz-lang-toggle', 'click', toggleQuizLanguage);

    initApp();
});
