manifest {
    apiVersion = 2,
    name = "Chaos Elemental Hit-and-Run",
    version = "1.0.0",
    author = "alice",
    description = "Deep-Wilderness Chaos Elemental neural boss script with level-20 run-south escape and banking.",
    category = "Combat",
    tags = { "boss", "wilderness", "neural-combat" },
    settings = {
        policy = { type = "string", default = "policies/chaos_ele_v1.rlg", label = "Policy" },
        flee_hp = { type = "number", default = 35, min = 15, max = 80, label = "Flee HP %" },
    },
    capabilities = {},
}

local CHAOS_ELE_ID = 3200
local WILDY_OPTS = { allow_wilderness = true, allowDangerZones = true }
local VARROCK_TELE = 1164

local function retreatSouth(api: Api)
    api.walk.near(3130, 3670, 0, 4, WILDY_OPTS)
    local _, z, _ = api.status.tile()
    if z ~= nil and z <= 3680 then
        api.interface.button(VARROCK_TELE)
        api.wait()
    else
        api.walk.near(3094, 3493, 0, 3, WILDY_OPTS)
    end
    api.interface.button(5621)
    api.interface.button(5622)
    if api.bank.openNearest().status == "done" then
        api.bank.depositAll()
        api.bank.close()
    end
end

return {
    tick = function(api: Api)
        local walkRes = api.walk.near(3265, 3925, 0, 4, WILDY_OPTS)
        if not walkRes.ok then
            api.stop("Unable to walk to Rogue's Castle")
        end
        local res = api.combat.neural({
            policy = api.settings.str("policy", "policies/chaos_ele_v1.rlg"),
            stochastic = false,
            stopOnNpcDead = CHAOS_ELE_ID,
            maxTicks = 240,
            fleeHpPct = math.floor(api.settings.num("flee_hp", 35)),
            fleeOutOfPrayer = true,
            emergencyHp = 25,
        })
        api.log("Chaos Elemental:", res.outcome, res.reason or "", "ticks:", res.ticks)
        if res.outcome == "flee" or res.outcome == "max_ticks" then
            retreatSouth(api)
            api.stop("Retreated to Edgeville: " .. res.outcome)
        elseif res.outcome == "player_dead" then
            api.stop("Died in deep Wilderness")
        end
        api.wait()
    end,
}
