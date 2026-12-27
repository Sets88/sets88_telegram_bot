"""Blocking calls of Replicate which can be stopped"""
import os
import threading
import time
from typing import Any

import httpx
import replicate
from replicate.exceptions import ModelError
from replicate.helpers import transform_output

import config
from logger import logger


if config.REPLICATE_API_KEY:
    os.environ['REPLICATE_API_TOKEN'] = config.REPLICATE_API_KEY


class PredictionLost(Exception):
    """The prediction was started and may be paid, but its result is unknown"""


STOPPABLE_POLL_INTERVAL = .2  # seconds, the user of a call is waiting
LONG_POLL_INTERVAL = 2  # when it is clear that it is not a phrase of a call but a long work
LONG_WORK = 15
MAX_POLL_FAILURES = 10  # in a row
REQUEST_TIMEOUT = httpx.Timeout(30, connect=5)


def _limit_request(request: httpx.Request) -> None:
    """The library switches timeouts off when a prediction is created without waiting, a lost connection would hang forever"""
    timeout = request.extensions.get('timeout') or {}
    limits = REQUEST_TIMEOUT.as_dict()
    request.extensions['timeout'] = {key: limits[key] if timeout.get(key) is None else timeout[key] for key in limits}


# Only for blocking calls: the hook doesn't fit the async client
replicate_client = replicate.Client(event_hooks={'request': [_limit_request]})


def _cancel(prediction: Any) -> None:
    try:
        prediction.cancel()
    except Exception as exc:
        logger.warning(f'Failed to cancel a prediction: {type(exc).__name__}: {exc}')


def _wait_or_cancel(prediction: Any, stop: threading.Event) -> None:
    failures = 0
    started = time.monotonic()
    while prediction.status in ('starting', 'processing'):
        is_long = time.monotonic() - started > LONG_WORK
        if stop.wait(LONG_POLL_INTERVAL if is_long else STOPPABLE_POLL_INTERVAL):
            _cancel(prediction)
            raise TimeoutError('the prediction is not needed anymore')
        try:
            prediction.reload()
            failures = 0
        except Exception as exc:
            # The prediction goes on and is paid for, whatever happens to the connection
            failures += 1
            logger.warning(f'Failed to check a prediction: {type(exc).__name__}: {exc}')
            if failures >= MAX_POLL_FAILURES:
                _cancel(prediction)
                raise PredictionLost(f'the connection is lost: {type(exc).__name__}: {exc}') from exc


def replicate_execute(replicate_id: str, input_data: dict, stop: threading.Event | None = None):
    """Blocks. The prediction is cancelled when `stop` is set, versions of models (with a colon) don't support it"""
    logger.info(input_data)
    if ':' in replicate_id:
        return replicate.run(replicate_id, input=input_data)
    # replicate.run returns the output of a model which is still working
    client = replicate_client
    prediction = client.models.predictions.create(replicate_id, input=input_data, wait=stop is None)
    if stop:
        # It is created without waiting: there is nothing to cancel until its id is known
        _wait_or_cancel(prediction, stop)
    else:
        prediction.wait()
    if prediction.status == 'failed':
        raise ModelError(prediction)
    if prediction.status != 'succeeded':
        raise RuntimeError(f'{replicate_id}: the prediction is {prediction.status}')
    output = transform_output(prediction.output, client)
    # Recognition gives also the time of every word
    return output['text'] if isinstance(output, dict) and 'text' in output else output
