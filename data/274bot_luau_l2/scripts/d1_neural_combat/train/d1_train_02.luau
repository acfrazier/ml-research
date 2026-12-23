manifest {
    apiVersion = 2,
    name = "Kalphite Queen Solo Neural",
    version = "1.1.0",
    author = "alice",
    description = "Fights both Kalphite Queen forms with one neural session and Camelot ripcord escape.",
    category = "Combat",
    tags = { "boss", "kq", "neural-combat" },
    settings = {
        max_ticks = { type = "number", default = 320, min = 120, max = 600, label = "Max Ticks" },
    },
    capabilities = {},
}

local KQ_FINAL_FORM = 1160
local CAMELOT_TELE_BTN = 1174
local PROTECT_MAGIC_BTN = 5621

local function dropProtectMagic(api: Api)
    local pray = api.stat("prayer")
    if not pray or pray.level <= 0 then return end
    local before = pray.level
    api.interface.button(PROTECT_MAGIC_BTN)
    api.wait()
    local after = api.stat("prayer")
    if after and after.level < before then
        api.interface.button(PROTECT_MAGIC_BTN)
    end
end

local function isCorpseOnly(api: Api)
    local seen = api.npcs({ name = "Kalphite Queen", radius = 15 })
    if #seen == 0 then return false end
    for _, npc in ipairs(seen) do
        if npc.maxHp == 0 or npc.hp > 0 then return false end
    end
    return true
end

return {
    tick = function(api: Api)
        if not api.status.inGame() then return end
        if isCorpseOnly(api) then
            api.wait()
            return
        end
        local res = api.combat.neural({
            policy = "pve",
            stochastic = false,
            stopOnNpcDead = KQ_FINAL_FORM,
            maxTicks = math.floor(api.settings.num("max_ticks", 320)),
            fleeHpPct = 28,
            fleeOutOfPrayer = true,
            emergencyHp = 22,
        })
        api.log("KQ outcome:", res.outcome, res.reason or "", "ticks:", res.ticks)
        if res.outcome == "flee" then
            api.interface.button(CAMELOT_TELE_BTN)
            api.wait()
            dropProtectMagic(api)
            api.stop("Escaped KQ chamber via Camelot: " .. tostring(res.reason))
        elseif res.outcome == "player_dead" then
            api.stop("Died to Kalphite Queen")
        end
        api.wait()
    end,
}
