manifest {
    apiVersion = 2,
    name = "Varrock Sewer Moss Giants",
    version = "1.0.0",
    author = "alice",
    description = "Greedy PvE neural combat loop for Varrock Sewer Moss Giants with Varrock tele escape.",
    category = "Combat",
    tags = { "pve", "neural-combat", "sewers" },
    settings = {
        max_ticks = { type = "number", default = 160, min = 60, max = 320, label = "Max Ticks" },
    },
    capabilities = {},
}

local MOSS_GIANT_ID = 112
local VARROCK_TELE = 1164
local slain = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then return end
        for _, npc in ipairs(api.npcs({ id = MOSS_GIANT_ID, radius = 15 })) do
            if npc.maxHp > 0 and npc.hp <= 0 then
                api.wait()
                return
            end
        end
        local res = api.combat.neural({
            policy = "pve",
            stochastic = false,
            stopOnNpcDead = MOSS_GIANT_ID,
            maxTicks = math.floor(api.settings.num("max_ticks", 160)),
            fleeHpPct = 25,
            emergencyHp = 15,
        })
        if res.outcome == "target_npc_dead" then
            slain += 1
            api.log("Moss Giant slain:", slain)
        elseif res.outcome == "flee" then
            api.interface.button(VARROCK_TELE)
            api.wait()
            api.stop("Teleported to Varrock: " .. tostring(res.reason))
        end
        api.wait()
    end,
}
