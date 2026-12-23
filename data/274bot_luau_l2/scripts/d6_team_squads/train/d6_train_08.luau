--!nonstrict
manifest {
    apiVersion = 2,
    name = "Rotating Tank and DPS Squad",
    version = "1.0.0",
    author = "274bot",
    description = "Leader tanks in melee defensive stance while teammates DPS, then rotates leader each kill.",
    category = "Combat",
    tags = { "team", "tank", "dps", "rotation" },
    settings = {
        targetNpc = { type = "string", default = "Lesser demon", label = "Target NPC" },
    },
    capabilities = {},
}

local SQUAD = { "alice", "bob", "carol", "dave" }

return {
    tick = function(api: Api)
        if not api.team.join(SQUAD) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("team missing")
        end

        local duty = st.isLeader and "tank" or "dps"
        local tx = st.isLeader and 3224 or (3220 + st.role)
        local tz = st.isLeader and 3218 or 3220

        api.team.signal("duty", { role = st.role, duty = duty }, { scope = "member" })
        local w = api.walk.to(tx, tz, 0)
        if w.failed then
            api.stop("could not move to " .. duty .. " tile")
        end

        local npc = api.settings.str("targetNpc", "Lesser demon")
        local outcome = api.combat.fight({
            target = { npc = npc },
            style = st.isLeader and "melee" or "ranged",
            meleeMode = st.isLeader and "defensive" or nil,
            rangedMode = (not st.isLeader) and "rapid" or nil,
            food = true,
            prayer = true,
            budgetTicks = 80,
        })

        api.log("duty=" .. duty, "combat=" .. outcome.kind)
        if st.isLeader then
            api.team.lead()
            api.wait()
        end

        api.team.signal("duty", nil)
        api.wait()
        api.stop("tank/dps wave finished")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
