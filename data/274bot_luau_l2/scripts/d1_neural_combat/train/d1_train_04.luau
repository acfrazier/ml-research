manifest {
    apiVersion = 2,
    name = "Delrith Silverlight Neural",
    version = "1.0.0",
    author = "alice",
    description = "Quest boss wrapper locking Silverlight equipped during PvE neural combat.",
    category = "Combat",
    tags = { "quest", "pve", "neural-combat" },
    settings = {
        emergency_hp = { type = "number", default = 14, min = 5, max = 50, label = "Emergency HP" },
    },
    capabilities = {},
}

local DELRITH_ID = 879
local VARROCK_TELE = 1164
local checked = false

return {
    tick = function(api: Api)
        if not checked then
            local hp = api.stat("hitpoints")
            if hp and hp.base < 20 then
                api.stop("Need at least 20 Hitpoints for Delrith")
            end
            checked = true
        end
        local res = api.combat.neural({
            policy = "pve",
            stochastic = false,
            stopOnNpcDead = DELRITH_ID,
            maxTicks = 160,
            fleeHpPct = 22,
            emergencyHp = math.floor(api.settings.num("emergency_hp", 14)),
            lockEquipSwitches = true,
        })
        api.log("Delrith session:", res.outcome, "ticks:", res.ticks)
        if res.outcome == "flee" then
            api.interface.button(VARROCK_TELE)
            api.wait()
            api.stop("Teleported out from Delrith: " .. tostring(res.reason))
        elseif res.outcome == "target_npc_dead" then
            api.stop("Delrith defeated!")
        end
        api.wait()
    end,
}
