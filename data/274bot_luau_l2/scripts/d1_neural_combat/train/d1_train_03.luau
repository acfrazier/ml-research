manifest {
    apiVersion = 2,
    name = "Edgeville 1v1 Neural Spar",
    version = "1.0.0",
    author = "bob",
    description = "Walks into low Wilderness for stochastic 1v1 PvP neural sparring and ditch escape.",
    category = "Combat",
    tags = { "pvp", "wilderness", "neural-combat" },
    settings = {
        stochastic = { type = "boolean", default = true, label = "Stochastic" },
        temperature = { type = "number", default = 0.8, min = 0.2, max = 1.5, label = "Temperature" },
        max_ticks = { type = "number", default = 200, min = 50, max = 400, label = "Round Ticks" },
    },
    capabilities = {},
}

local SAFE_DITCH_Z = 3520
local WILDY_OPTS = { allow_wilderness = true, allowDangerZones = true }

local function clearOverheads(api: Api)
    api.interface.button(5621)
    api.interface.button(5622)
    api.interface.button(5623)
end

return {
    tick = function(api: Api)
        local walkRes = api.walk.to(3128, 3558, 0, WILDY_OPTS)
        if not walkRes.ok then
            api.stop("Failed to stage in Wilderness")
        end
        local res = api.combat.neural({
            policy = "pvp",
            stochastic = api.settings.bool("stochastic", true),
            temperature = api.settings.num("temperature", 0.8),
            maxTicks = math.floor(api.settings.num("max_ticks", 200)),
            fleeHpPct = 30,
            fleeOutOfPrayer = true,
            emergencyHp = 18,
        })
        api.log("Spar ended:", res.outcome, res.reason or "")
        local _, z, _ = api.status.tile()
        if z ~= nil and z > SAFE_DITCH_Z then
            api.walk.near(3094, 3493, 0, 3, WILDY_OPTS)
        end
        clearOverheads(api)
        api.stop("Spar complete: " .. res.outcome)
    end,
}
