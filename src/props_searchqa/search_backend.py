"""SearchQA episodes using the stock projection, history, and reward."""
from agent_system.environments.env_manager import SearchEnvironmentManager
from agent_system.environments.env_package.search.envs import SearchMultiProcessEnv
from agent_system.environments.env_package.search.projection import search_projection
from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv


class SearchSlot:
    def __init__(self, config):
        self.worker = SearchEnv(config.search)
        self.max_steps = config.max_steps

    def reset(self, kwargs):
        observation, info = SearchMultiProcessEnv._sync_reset(self, self.worker, kwargs[0])
        return [observation], [info]

    def step(self, actions):
        observation, reward, done, info = SearchMultiProcessEnv._sync_step(self, self.worker, actions[0])
        return [observation], [reward], [done], [info]

    @property
    def get_admissible_commands(self):
        # Search queries and answers are free-form, so there is no action inventory.
        return [[]]


class SearchTaskPool:
    def __init__(self, config, games):
        self.config = config
        self.games = games
        self.bulk_retrieval_url = config.env.search.search_url.rsplit('/', 1)[0] + '/retrieve_batch'
        self.bulk_retrieval_window = int(config.env.search.get('bulk_retrieval_window', 12))

    def start_spec(self, spec):
        slot = SearchSlot(self.config.env)
        manager = SearchEnvironmentManager(slot, search_projection, self.config)
        try:
            obs, infos = manager.reset([spec["env_kwargs"]])
        except Exception:
            slot.worker.close()
            raise
        return manager, obs, infos

    @staticmethod
    def close(manager):
        manager.envs.worker.close()

